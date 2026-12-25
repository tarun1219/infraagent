"""Kubernetes witnesses and faulty variants.

Each variant is (class, phrase quoted from the prompt, old, new, assertion).
The assertion holds on the witness and must fail on the variant.
"""

def pod(ind, sa, containers, extra=""):
    text = f"""serviceAccountName: {sa}
automountServiceAccountToken: false
securityContext:
  runAsNonRoot: true
  runAsUser: 10001
  fsGroup: 10001
  seccompProfile:
    type: RuntimeDefault
{extra}containers:
{containers}"""
    return "\n".join(" " * ind + l if l else l for l in text.splitlines())

def ctr(name, image, port, mounts=""):
    return f"""- name: {name}
  image: {image}
  ports:
  - containerPort: {port}
  securityContext:
    allowPrivilegeEscalation: false
    readOnlyRootFilesystem: true
    capabilities:
      drop: ["ALL"]
  resources:
    requests: {{cpu: 100m, memory: 128Mi}}
    limits: {{cpu: 500m, memory: 512Mi}}
  readinessProbe:
    tcpSocket: {{port: {port}}}
  livenessProbe:
    tcpSocket: {{port: {port}}}
{mounts}"""

def sa(name, ns=None):
    n = f"\n  namespace: {ns}" if ns else ""
    return f"""apiVersion: v1
kind: ServiceAccount
metadata:
  name: {name}{n}
automountServiceAccountToken: false
---
"""

def workload(kind, name, ns, replicas, podspec, extra=""):
    n = f"\n  namespace: {ns}" if ns else ""
    return f"""apiVersion: apps/v1
kind: {kind}
metadata:
  name: {name}{n}
spec:
  replicas: {replicas}
{extra}  selector:
    matchLabels:
      app: {name}
  template:
    metadata:
      labels:
        app: {name}
    spec:
{podspec}
"""

def service(name, ns, app, port, line):
    n = f"\n  namespace: {ns}" if ns else ""
    return f"""---
apiVersion: v1
kind: Service
metadata:
  name: {name}{n}
spec:
  {line}
  selector:
    app: {app}
  ports:
  - port: {port}
    targetPort: {port}
"""

def hpa(kind, target, lo, hi, cpu):
    return f"""---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: {target}-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: {kind}
    name: {target}
  minReplicas: {lo}
  maxReplicas: {hi}
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: {cpu}
"""

def claim(size, cls):
    return f"""  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOnce"]
      storageClassName: {cls}
      resources:
        requests:
          storage: {size}
"""

MOUNT = """  volumeMounts:
  - name: data
    mountPath: /data
"""
T = {}

T["k8s-001"] = ("""apiVersion: v1
kind: ConfigMap
metadata:
  name: app-config
  namespace: default
data:
  APP_ENV: production
  LOG_LEVEL: info
""", [
 ("IDENT", "named app-config", "name: app-config", "name: application-config", lambda k: k.has("ConfigMap", "app-config")),
 ("VALUE", "APP_ENV=production", "APP_ENV: production", "APP_ENV: staging", lambda k: k.get("ConfigMap", "data.APP_ENV") == ["production"]),
 ("OMIT", "LOG_LEVEL=info", "  LOG_LEVEL: info\n", "", lambda k: k.get("ConfigMap", "data.LOG_LEVEL") == ["info"]),
])

T["k8s-002"] = ("""apiVersion: v1
kind: Secret
metadata:
  name: db-credentials
  namespace: backend
type: Opaque
data:
  username: dXNlcg==
  password: cGFzc3dvcmQ=
""", [
 ("IDENT", "named db-credentials", "name: db-credentials", "name: database-credentials", lambda k: k.has("Secret", "db-credentials")),
 ("VALUE", "in the backend namespace", "namespace: backend", "namespace: frontend", lambda k: k.get("Secret", "metadata.namespace") == ["backend"]),
 ("OMIT", "password (cGFzc3dvcmQ=)", "  password: cGFzc3dvcmQ=\n", "", lambda k: k.get("Secret", "data.password") == ["cGFzc3dvcmQ="]),
])

T["k8s-011"] = (sa("user-api", "backend") + workload("Deployment", "user-api", "backend", 3,
    pod(6, "user-api", ctr("user-api", "myregistry/user-api:v1.5", 3000)))
    + service("user-api-svc", "backend", "user-api", 3000, "type: ClusterIP"), [
 ("IDENT", "Service named user-api-svc", "name: user-api-svc", "name: user-service", lambda k: k.has("Service", "user-api-svc")),
 ("VALUE", "with 3 replicas", "replicas: 3", "replicas: 1", lambda k: k.get("Deployment", "spec.replicas") == [3]),
 ("OMIT", "a ClusterIP Service named user-api-svc", service("user-api-svc", "backend", "user-api", 3000, "type: ClusterIP"), "", lambda k: len(k.kind("Service")) == 1),
 ("LINK", "Service selector matches the Deployment pod labels", "  type: ClusterIP\n  selector:\n    app: user-api", "  type: ClusterIP\n  selector:\n    app: users-api", lambda k: k.selects("Service", "Deployment")),
])

T["k8s-012"] = (sa("postgres", "databases") + workload("StatefulSet", "postgres", "databases", 3,
    pod(6, "postgres", ctr("postgres", "postgres:15", 5432, MOUNT)), "  serviceName: postgres\n")
    + claim("20Gi", "standard") + service("postgres", "databases", "postgres", 5432, "clusterIP: None"), [
 ("IDENT", "running postgres:15", "image: postgres:15", "image: mysql:8.4", lambda k: k.images("StatefulSet") == ["postgres:15"]),
 ("VALUE", "requesting 20Gi", "storage: 20Gi", "storage: 2Gi", lambda k: k.get("StatefulSet", "spec.volumeClaimTemplates.0.spec.resources.requests.storage") == ["20Gi"]),
 ("OMIT", "a headless Service named postgres", "  clusterIP: None\n", "", lambda k: k.get("Service", "spec.clusterIP") == ["None"]),
 ("LINK", "headless StatefulSet", "serviceName: postgres", "serviceName: postgres-db", lambda k: k.get("StatefulSet", "spec.serviceName") == k.get("Service", "metadata.name")),
])

T["k8s-021"] = (sa("elasticsearch") + workload("StatefulSet", "elasticsearch", None, 3,
    pod(6, "elasticsearch", ctr("elasticsearch", "elasticsearch:8.11", 9200, MOUNT)), "  serviceName: elasticsearch\n")
    + claim("50Gi", "fast-ssd") + hpa("StatefulSet", "elasticsearch", 3, 9, 60), [
 ("IDENT", "fast-ssd storage", "storageClassName: fast-ssd", "storageClassName: standard", lambda k: k.get("StatefulSet", "spec.volumeClaimTemplates.0.spec.storageClassName") == ["fast-ssd"]),
 ("VALUE", "at 60% CPU", "averageUtilization: 60", "averageUtilization: 95", lambda k: k.get("HorizontalPodAutoscaler", "spec.metrics.0.resource.target.averageUtilization") == [60]),
 ("OMIT", "an HPA scaling from 3 to 9 replicas", hpa("StatefulSet", "elasticsearch", 3, 9, 60), "", lambda k: len(k.kind("HorizontalPodAutoscaler")) == 1),
 ("LINK", "an HPA scaling from 3 to 9 replicas", "    kind: StatefulSet\n    name: elasticsearch", "    kind: StatefulSet\n    name: elastic", lambda k: k.get("HorizontalPodAutoscaler", "spec.scaleTargetRef.name") == ["elasticsearch"]),
])

PDB = """---
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: payment-service-pdb
spec:
  minAvailable: 2
  selector:
    matchLabels:
      app: payment-service
"""
T["k8s-022"] = (sa("payment-service") + workload("Deployment", "payment-service", None, 3,
    pod(6, "payment-service", ctr("payment-service", "myregistry/payment-service:v1.0", 8080)))
    + hpa("Deployment", "payment-service", 3, 10, 70) + PDB, [
 ("IDENT", "Deployment named payment-service", "kind: Deployment\nmetadata:\n  name: payment-service", "kind: Deployment\nmetadata:\n  name: payments", lambda k: k.has("Deployment", "payment-service")),
 ("VALUE", "minAvailable=2", "minAvailable: 2", "minAvailable: 0", lambda k: k.get("PodDisruptionBudget", "spec.minAvailable") == [2]),
 ("OMIT", "a PodDisruptionBudget ensuring minAvailable=2", PDB, "", lambda k: len(k.kind("PodDisruptionBudget")) == 1),
 ("LINK", "a PodDisruptionBudget ensuring minAvailable=2", PDB, PDB.replace("app: payment-service", "app: payments"), lambda k: k.selects("PodDisruptionBudget", "Deployment", "spec.selector.matchLabels")),
])

T["k8s-031"] = (sa("secure-api", "production") + workload("Deployment", "secure-api", "production", 2,
    pod(6, "secure-api", ctr("api", "myregistry/api:v3.0", 8080)).replace("runAsUser: 10001", "runAsUser: 1000")), [
 ("IDENT", "running myregistry/api:v3.0", "myregistry/api:v3.0", "myregistry/api:v2.0", lambda k: k.images("Deployment") == ["myregistry/api:v3.0"]),
 ("VALUE", "readOnlyRootFilesystem=true", "readOnlyRootFilesystem: true", "readOnlyRootFilesystem: false", lambda k: k.ctx("Deployment", "readOnlyRootFilesystem") == [True]),
 ("OMIT", "seccompProfile RuntimeDefault", "        seccompProfile:\n          type: RuntimeDefault\n", "", lambda k: k.get("Deployment", "spec.template.spec.securityContext.seccompProfile.type") == ["RuntimeDefault"]),
])

EGRESS_DNS = """  - ports:
    - protocol: UDP
      port: 53
"""
T["k8s-032"] = ("""apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: strict-netpol
  namespace: production
spec:
  podSelector: {}
  policyTypes: ["Ingress", "Egress"]
  ingress:
  - from:
    - namespaceSelector:
        matchLabels:
          env: monitoring
    - namespaceSelector:
        matchLabels:
          kubernetes.io/metadata.name: frontend
    ports:
    - protocol: TCP
      port: 8080
  egress:
  - to:
    - namespaceSelector:
        matchLabels:
          kubernetes.io/metadata.name: databases
    ports:
    - protocol: TCP
      port: 5432
""" + EGRESS_DNS, [
 ("IDENT", "in namespace production", "namespace: production", "namespace: staging", lambda k: k.get("NetworkPolicy", "metadata.namespace") == ["production"]),
 ("VALUE", "allows ingress to port 8080", "port: 8080", "port: 80", lambda k: k.get("NetworkPolicy", "spec.ingress.0.ports.0.port") == [8080]),
 ("OMIT", "port 53 UDP for DNS", EGRESS_DNS, "", lambda k: any(p.get("port") == 53 and p.get("protocol") == "UDP" for r in k.kind("NetworkPolicy")[0]["spec"]["egress"] for p in r.get("ports", []))),
 ("LINK", "label env=monitoring", "env: monitoring", "env: observability", lambda k: {"env": "monitoring"} in [f["namespaceSelector"].get("matchLabels") for f in k.kind("NetworkPolicy")[0]["spec"]["ingress"][0]["from"]]),
])

NS = "three-tier"
T["k8s-041"] = (sa("frontend", NS) + workload("Deployment", "frontend", NS, 3, pod(6, "frontend", ctr("nginx", "nginx:1.27", 80)))
    + service("frontend", NS, "frontend", 80, "type: LoadBalancer") + "---\n"
    + sa("backend", NS) + workload("Deployment", "backend", NS, 3, pod(6, "backend", ctr("api", "myregistry/api:v2.0", 8080)))
    + service("backend", NS, "backend", 8080, "type: ClusterIP") + "---\n"
    + sa("redis", NS) + workload("StatefulSet", "redis", NS, 3, pod(6, "redis", ctr("redis", "redis:7.2", 6379)), "  serviceName: redis\n")
    + service("redis", NS, "redis", 6379, "clusterIP: None"), [
 ("IDENT", "Redis StatefulSet (redis:7.2, 3 replicas)", "image: redis:7.2", "image: memcached:1.6", lambda k: k.images("StatefulSet") == ["redis:7.2"]),
 ("VALUE", "LoadBalancer Service on port 80", "type: LoadBalancer", "type: ClusterIP", lambda k: k.get("Service", "spec.type")[0] == "LoadBalancer"),
 ("OMIT", "ClusterIP Service on port 8080", service("backend", NS, "backend", 8080, "type: ClusterIP"), "", lambda k: k.has("Service", "backend")),
 ("LINK", "LoadBalancer Service on port 80", "type: LoadBalancer\n  selector:\n    app: frontend", "type: LoadBalancer\n  selector:\n    app: web", lambda k: k.selects("Service", "Deployment")),
])

NM = "microservices"
BINDING = f"""---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: pod-reader
  namespace: {NM}
subjects:
- kind: ServiceAccount
  name: frontend
  namespace: {NM}
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: pod-reader
"""
T["k8s-042"] = (sa("frontend", NM) + workload("Deployment", "frontend", NM, 2, pod(6, "frontend", ctr("frontend", "myregistry/frontend:v1.0", 8080)))
    + service("frontend", NM, "frontend", 8080, "type: ClusterIP") + f"""---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: pod-reader
  namespace: {NM}
rules:
- apiGroups: [""]
  resources: ["pods"]
  verbs: ["get", "list", "watch"]
""" + BINDING + f"""---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: inter-service
  namespace: {NM}
spec:
  podSelector: {{}}
  policyTypes: ["Ingress"]
  ingress:
  - from:
    - podSelector: {{}}
    ports:
    - protocol: TCP
      port: 8080
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: frontend
  namespace: {NM}
spec:
  tls:
  - hosts: ["app.example.com"]
    secretName: frontend-tls
  rules:
  - host: app.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: frontend
            port:
              number: 8080
""", [
 ("IDENT", "RBAC for pod reader", 'resources: ["pods"]', 'resources: ["services"]', lambda k: k.get("Role", "rules.0.resources") == [["pods"]]),
 ("VALUE", "inter-service traffic only on port 8080", "    - protocol: TCP\n      port: 8080", "    - protocol: TCP\n      port: 9090", lambda k: k.get("NetworkPolicy", "spec.ingress.0.ports.0.port") == [8080]),
 ("OMIT", "an Ingress with TLS", '  tls:\n  - hosts: ["app.example.com"]\n    secretName: frontend-tls\n', "", lambda k: k.get("Ingress", "spec.tls") != [None]),
 ("LINK", "RoleBinding (RBAC for pod reader)", BINDING, BINDING.replace("- kind: ServiceAccount\n  name: frontend", "- kind: ServiceAccount\n  name: default"), lambda k: k.get("RoleBinding", "subjects.0.name") == k.get("Deployment", "spec.template.spec.serviceAccountName")),
])
