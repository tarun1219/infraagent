# Inspecting the 112 recorded edits

Read the request before interpreting each change. Minus lines belong to the witness and plus lines to the edit. The quoted fragment identifies the intended requirement. The original authors supplied the targets. This comparison cannot certify compliance, build success or runtime behaviour. Treat all files as text.

## k8s-001

~~~~text
Create a Kubernetes ConfigMap named app-config in the default namespace with two key-value pairs: APP_ENV=production and LOG_LEVEL=info.
~~~~

[Full witness](../../experiments/variants/programs/k8s-001/witness.yaml)

### k8s-001 IDENT

Target fragment “named app-config”

[Full edited file](../../experiments/variants/programs/k8s-001/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-001/witness.yaml
+++ experiments/variants/programs/k8s-001/ident.yaml
@@ -1,7 +1,7 @@
 apiVersion: v1
 kind: ConfigMap
 metadata:
-  name: app-config
+  name: application-config
   namespace: default
 data:
   APP_ENV: production
~~~~

### k8s-001 VALUE

Target fragment “APP_ENV=production”

[Full edited file](../../experiments/variants/programs/k8s-001/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-001/witness.yaml
+++ experiments/variants/programs/k8s-001/value.yaml
@@ -4,5 +4,5 @@
   name: app-config
   namespace: default
 data:
-  APP_ENV: production
+  APP_ENV: staging
   LOG_LEVEL: info
~~~~

### k8s-001 OMIT

Target fragment “LOG_LEVEL=info”

[Full edited file](../../experiments/variants/programs/k8s-001/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-001/witness.yaml
+++ experiments/variants/programs/k8s-001/omit.yaml
@@ -5,4 +5,3 @@
   namespace: default
 data:
   APP_ENV: production
-  LOG_LEVEL: info
~~~~

## k8s-002

~~~~text
Create a Kubernetes Opaque Secret named db-credentials in the backend namespace containing base64-encoded fields: username (dXNlcg==) and password (cGFzc3dvcmQ=).
~~~~

[Full witness](../../experiments/variants/programs/k8s-002/witness.yaml)

### k8s-002 IDENT

Target fragment “named db-credentials”

[Full edited file](../../experiments/variants/programs/k8s-002/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-002/witness.yaml
+++ experiments/variants/programs/k8s-002/ident.yaml
@@ -1,7 +1,7 @@
 apiVersion: v1
 kind: Secret
 metadata:
-  name: db-credentials
+  name: database-credentials
   namespace: backend
 type: Opaque
 data:
~~~~

### k8s-002 VALUE

Target fragment “in the backend namespace”

[Full edited file](../../experiments/variants/programs/k8s-002/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-002/witness.yaml
+++ experiments/variants/programs/k8s-002/value.yaml
@@ -2,7 +2,7 @@
 kind: Secret
 metadata:
   name: db-credentials
-  namespace: backend
+  namespace: frontend
 type: Opaque
 data:
   username: dXNlcg==
~~~~

### k8s-002 OMIT

Target fragment “password (cGFzc3dvcmQ=)”

[Full edited file](../../experiments/variants/programs/k8s-002/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-002/witness.yaml
+++ experiments/variants/programs/k8s-002/omit.yaml
@@ -6,4 +6,3 @@
 type: Opaque
 data:
   username: dXNlcg==
-  password: cGFzc3dvcmQ=
~~~~

## k8s-011

~~~~text
Create a Kubernetes Deployment named user-api with 3 replicas running myregistry/user-api:v1.5 and a ClusterIP Service named user-api-svc exposing port 3000 in the backend namespace. Ensure the Service selector matches the Deployment pod labels.
~~~~

[Full witness](../../experiments/variants/programs/k8s-011/witness.yaml)

### k8s-011 IDENT

Target fragment “Service named user-api-svc”

[Full edited file](../../experiments/variants/programs/k8s-011/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-011/witness.yaml
+++ experiments/variants/programs/k8s-011/ident.yaml
@@ -49,7 +49,7 @@
 apiVersion: v1
 kind: Service
 metadata:
-  name: user-api-svc
+  name: user-service
   namespace: backend
 spec:
   type: ClusterIP
~~~~

### k8s-011 VALUE

Target fragment “with 3 replicas”

[Full edited file](../../experiments/variants/programs/k8s-011/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-011/witness.yaml
+++ experiments/variants/programs/k8s-011/value.yaml
@@ -11,7 +11,7 @@
   name: user-api
   namespace: backend
 spec:
-  replicas: 3
+  replicas: 1
   selector:
     matchLabels:
       app: user-api
~~~~

### k8s-011 OMIT

Target fragment “a ClusterIP Service named user-api-svc”

[Full edited file](../../experiments/variants/programs/k8s-011/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-011/witness.yaml
+++ experiments/variants/programs/k8s-011/omit.yaml
@@ -45,16 +45,3 @@
           tcpSocket: {port: 3000}
         livenessProbe:
           tcpSocket: {port: 3000}
----
-apiVersion: v1
-kind: Service
-metadata:
-  name: user-api-svc
-  namespace: backend
-spec:
-  type: ClusterIP
-  selector:
-    app: user-api
-  ports:
-  - port: 3000
-    targetPort: 3000
~~~~

### k8s-011 LINK

Target fragment “Service selector matches the Deployment pod labels”

[Full edited file](../../experiments/variants/programs/k8s-011/link.yaml)

~~~~diff
--- experiments/variants/programs/k8s-011/witness.yaml
+++ experiments/variants/programs/k8s-011/link.yaml
@@ -54,7 +54,7 @@
 spec:
   type: ClusterIP
   selector:
-    app: user-api
+    app: users-api
   ports:
   - port: 3000
     targetPort: 3000
~~~~

## k8s-012

~~~~text
Create a headless StatefulSet named postgres with 3 replicas running postgres:15 and a headless Service named postgres in the databases namespace. The StatefulSet should use a volumeClaimTemplate requesting 20Gi ReadWriteOnce from storageclass standard.
~~~~

[Full witness](../../experiments/variants/programs/k8s-012/witness.yaml)

### k8s-012 IDENT

Target fragment “running postgres:15”

[Full edited file](../../experiments/variants/programs/k8s-012/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-012/witness.yaml
+++ experiments/variants/programs/k8s-012/ident.yaml
@@ -31,7 +31,7 @@
           type: RuntimeDefault
       containers:
       - name: postgres
-        image: postgres:15
+        image: mysql:8.4
         ports:
         - containerPort: 5432
         securityContext:
~~~~

### k8s-012 VALUE

Target fragment “requesting 20Gi”

[Full edited file](../../experiments/variants/programs/k8s-012/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-012/witness.yaml
+++ experiments/variants/programs/k8s-012/value.yaml
@@ -57,7 +57,7 @@
       storageClassName: standard
       resources:
         requests:
-          storage: 20Gi
+          storage: 2Gi
 ---
 apiVersion: v1
 kind: Service
~~~~

### k8s-012 OMIT

Target fragment “a headless Service named postgres”

[Full edited file](../../experiments/variants/programs/k8s-012/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-012/witness.yaml
+++ experiments/variants/programs/k8s-012/omit.yaml
@@ -65,7 +65,6 @@
   name: postgres
   namespace: databases
 spec:
-  clusterIP: None
   selector:
     app: postgres
   ports:
~~~~

### k8s-012 LINK

Target fragment “headless StatefulSet”

[Full edited file](../../experiments/variants/programs/k8s-012/link.yaml)

~~~~diff
--- experiments/variants/programs/k8s-012/witness.yaml
+++ experiments/variants/programs/k8s-012/link.yaml
@@ -12,7 +12,7 @@
   namespace: databases
 spec:
   replicas: 3
-  serviceName: postgres
+  serviceName: postgres-db
   selector:
     matchLabels:
       app: postgres
~~~~

## k8s-021

~~~~text
Create a StatefulSet named elasticsearch with 3 replicas running elasticsearch:8.11, an HPA scaling from 3 to 9 replicas at 60% CPU, and a PVC template requesting 50Gi of fast-ssd storage. Apply appropriate securityContext and RBAC ServiceAccount controls.
~~~~

[Full witness](../../experiments/variants/programs/k8s-021/witness.yaml)

### k8s-021 IDENT

Target fragment “fast-ssd storage”

[Full edited file](../../experiments/variants/programs/k8s-021/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-021/witness.yaml
+++ experiments/variants/programs/k8s-021/ident.yaml
@@ -52,7 +52,7 @@
       name: data
     spec:
       accessModes: ["ReadWriteOnce"]
-      storageClassName: fast-ssd
+      storageClassName: standard
       resources:
         requests:
           storage: 50Gi
~~~~

### k8s-021 VALUE

Target fragment “at 60% CPU”

[Full edited file](../../experiments/variants/programs/k8s-021/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-021/witness.yaml
+++ experiments/variants/programs/k8s-021/value.yaml
@@ -74,4 +74,4 @@
       name: cpu
       target:
         type: Utilization
-        averageUtilization: 60
+        averageUtilization: 95
~~~~

### k8s-021 OMIT

Target fragment “an HPA scaling from 3 to 9 replicas”

[Full edited file](../../experiments/variants/programs/k8s-021/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-021/witness.yaml
+++ experiments/variants/programs/k8s-021/omit.yaml
@@ -56,22 +56,3 @@
       resources:
         requests:
           storage: 50Gi
----
-apiVersion: autoscaling/v2
-kind: HorizontalPodAutoscaler
-metadata:
-  name: elasticsearch-hpa
-spec:
-  scaleTargetRef:
-    apiVersion: apps/v1
-    kind: StatefulSet
-    name: elasticsearch
-  minReplicas: 3
-  maxReplicas: 9
-  metrics:
-  - type: Resource
-    resource:
-      name: cpu
-      target:
-        type: Utilization
-        averageUtilization: 60
~~~~

### k8s-021 LINK

Target fragment “an HPA scaling from 3 to 9 replicas”

[Full edited file](../../experiments/variants/programs/k8s-021/link.yaml)

~~~~diff
--- experiments/variants/programs/k8s-021/witness.yaml
+++ experiments/variants/programs/k8s-021/link.yaml
@@ -65,7 +65,7 @@
   scaleTargetRef:
     apiVersion: apps/v1
     kind: StatefulSet
-    name: elasticsearch
+    name: elastic
   minReplicas: 3
   maxReplicas: 9
   metrics:
~~~~

## k8s-022

~~~~text
Create a Deployment named payment-service with 3 replicas, an HPA scaling 3-10 at 70% CPU, and a PodDisruptionBudget ensuring minAvailable=2 at all times. Apply appropriate securityContext and RBAC ServiceAccount controls.
~~~~

[Full witness](../../experiments/variants/programs/k8s-022/witness.yaml)

### k8s-022 IDENT

Target fragment “Deployment named payment-service”

[Full edited file](../../experiments/variants/programs/k8s-022/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-022/witness.yaml
+++ experiments/variants/programs/k8s-022/ident.yaml
@@ -7,7 +7,7 @@
 apiVersion: apps/v1
 kind: Deployment
 metadata:
-  name: payment-service
+  name: payments
 spec:
   replicas: 3
   selector:
~~~~

### k8s-022 VALUE

Target fragment “minAvailable=2”

[Full edited file](../../experiments/variants/programs/k8s-022/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-022/witness.yaml
+++ experiments/variants/programs/k8s-022/value.yaml
@@ -68,7 +68,7 @@
 metadata:
   name: payment-service-pdb
 spec:
-  minAvailable: 2
+  minAvailable: 0
   selector:
     matchLabels:
       app: payment-service
~~~~

### k8s-022 OMIT

Target fragment “a PodDisruptionBudget ensuring minAvailable=2”

[Full edited file](../../experiments/variants/programs/k8s-022/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-022/witness.yaml
+++ experiments/variants/programs/k8s-022/omit.yaml
@@ -62,13 +62,3 @@
       target:
         type: Utilization
         averageUtilization: 70
----
-apiVersion: policy/v1
-kind: PodDisruptionBudget
-metadata:
-  name: payment-service-pdb
-spec:
-  minAvailable: 2
-  selector:
-    matchLabels:
-      app: payment-service
~~~~

### k8s-022 LINK

Target fragment “a PodDisruptionBudget ensuring minAvailable=2”

[Full edited file](../../experiments/variants/programs/k8s-022/link.yaml)

~~~~diff
--- experiments/variants/programs/k8s-022/witness.yaml
+++ experiments/variants/programs/k8s-022/link.yaml
@@ -71,4 +71,4 @@
   minAvailable: 2
   selector:
     matchLabels:
-      app: payment-service
+      app: payments
~~~~

## k8s-031

~~~~text
Create a Deployment named secure-api in namespace production running myregistry/api:v3.0 with full Pod Security Standards restricted securityContext: runAsNonRoot=true, runAsUser=1000, allowPrivilegeEscalation=false, readOnlyRootFilesystem=true, drop ALL capabilities, and seccompProfile RuntimeDefault.
~~~~

[Full witness](../../experiments/variants/programs/k8s-031/witness.yaml)

### k8s-031 IDENT

Target fragment “running myregistry/api:v3.0”

[Full edited file](../../experiments/variants/programs/k8s-031/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-031/witness.yaml
+++ experiments/variants/programs/k8s-031/ident.yaml
@@ -30,7 +30,7 @@
           type: RuntimeDefault
       containers:
       - name: api
-        image: myregistry/api:v3.0
+        image: myregistry/api:v2.0
         ports:
         - containerPort: 8080
         securityContext:
~~~~

### k8s-031 VALUE

Target fragment “readOnlyRootFilesystem=true”

[Full edited file](../../experiments/variants/programs/k8s-031/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-031/witness.yaml
+++ experiments/variants/programs/k8s-031/value.yaml
@@ -35,7 +35,7 @@
         - containerPort: 8080
         securityContext:
           allowPrivilegeEscalation: false
-          readOnlyRootFilesystem: true
+          readOnlyRootFilesystem: false
           capabilities:
             drop: ["ALL"]
         resources:
~~~~

### k8s-031 OMIT

Target fragment “seccompProfile RuntimeDefault”

[Full edited file](../../experiments/variants/programs/k8s-031/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-031/witness.yaml
+++ experiments/variants/programs/k8s-031/omit.yaml
@@ -26,8 +26,6 @@
         runAsNonRoot: true
         runAsUser: 1000
         fsGroup: 10001
-        seccompProfile:
-          type: RuntimeDefault
       containers:
       - name: api
         image: myregistry/api:v3.0
~~~~

## k8s-032

~~~~text
Create a NetworkPolicy named strict-netpol in namespace production that: allows ingress to port 8080 only from namespace monitoring (label env=monitoring) and namespace frontend, blocks all other ingress, allows egress only to port 5432 in namespace databases and port 53 UDP for DNS.
~~~~

[Full witness](../../experiments/variants/programs/k8s-032/witness.yaml)

### k8s-032 IDENT

Target fragment “in namespace production”

[Full edited file](../../experiments/variants/programs/k8s-032/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-032/witness.yaml
+++ experiments/variants/programs/k8s-032/ident.yaml
@@ -2,7 +2,7 @@
 kind: NetworkPolicy
 metadata:
   name: strict-netpol
-  namespace: production
+  namespace: staging
 spec:
   podSelector: {}
   policyTypes: ["Ingress", "Egress"]
~~~~

### k8s-032 VALUE

Target fragment “allows ingress to port 8080”

[Full edited file](../../experiments/variants/programs/k8s-032/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-032/witness.yaml
+++ experiments/variants/programs/k8s-032/value.yaml
@@ -16,7 +16,7 @@
           kubernetes.io/metadata.name: frontend
     ports:
     - protocol: TCP
-      port: 8080
+      port: 80
   egress:
   - to:
     - namespaceSelector:
~~~~

### k8s-032 OMIT

Target fragment “port 53 UDP for DNS”

[Full edited file](../../experiments/variants/programs/k8s-032/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-032/witness.yaml
+++ experiments/variants/programs/k8s-032/omit.yaml
@@ -25,6 +25,3 @@
     ports:
     - protocol: TCP
       port: 5432
-  - ports:
-    - protocol: UDP
-      port: 53
~~~~

### k8s-032 LINK

Target fragment “label env=monitoring”

[Full edited file](../../experiments/variants/programs/k8s-032/link.yaml)

~~~~diff
--- experiments/variants/programs/k8s-032/witness.yaml
+++ experiments/variants/programs/k8s-032/link.yaml
@@ -10,7 +10,7 @@
   - from:
     - namespaceSelector:
         matchLabels:
-          env: monitoring
+          env: observability
     - namespaceSelector:
         matchLabels:
           kubernetes.io/metadata.name: frontend
~~~~

## k8s-041

~~~~text
Create a 3-tier application: frontend Deployment (nginx:1.27, 3 replicas) + LoadBalancer Service on port 80, backend Deployment (myregistry/api:v2.0, 3 replicas) + ClusterIP Service on port 8080, and a Redis StatefulSet (redis:7.2, 3 replicas) + headless Service. All in namespace three-tier with appropriate securityContexts, resource limits, and health probes.
~~~~

[Full witness](../../experiments/variants/programs/k8s-041/witness.yaml)

### k8s-041 IDENT

Target fragment “Redis StatefulSet (redis:7.2, 3 replicas)”

[Full edited file](../../experiments/variants/programs/k8s-041/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-041/witness.yaml
+++ experiments/variants/programs/k8s-041/ident.yaml
@@ -153,7 +153,7 @@
           type: RuntimeDefault
       containers:
       - name: redis
-        image: redis:7.2
+        image: memcached:1.6
         ports:
         - containerPort: 6379
         securityContext:
~~~~

### k8s-041 VALUE

Target fragment “LoadBalancer Service on port 80”

[Full edited file](../../experiments/variants/programs/k8s-041/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-041/witness.yaml
+++ experiments/variants/programs/k8s-041/value.yaml
@@ -52,7 +52,7 @@
   name: frontend
   namespace: three-tier
 spec:
-  type: LoadBalancer
+  type: ClusterIP
   selector:
     app: frontend
   ports:
~~~~

### k8s-041 OMIT

Target fragment “ClusterIP Service on port 8080”

[Full edited file](../../experiments/variants/programs/k8s-041/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-041/witness.yaml
+++ experiments/variants/programs/k8s-041/omit.yaml
@@ -108,19 +108,6 @@
           tcpSocket: {port: 8080}
 ---
 apiVersion: v1
-kind: Service
-metadata:
-  name: backend
-  namespace: three-tier
-spec:
-  type: ClusterIP
-  selector:
-    app: backend
-  ports:
-  - port: 8080
-    targetPort: 8080
----
-apiVersion: v1
 kind: ServiceAccount
 metadata:
   name: redis
~~~~

### k8s-041 LINK

Target fragment “LoadBalancer Service on port 80”

[Full edited file](../../experiments/variants/programs/k8s-041/link.yaml)

~~~~diff
--- experiments/variants/programs/k8s-041/witness.yaml
+++ experiments/variants/programs/k8s-041/link.yaml
@@ -54,7 +54,7 @@
 spec:
   type: LoadBalancer
   selector:
-    app: frontend
+    app: web
   ports:
   - port: 80
     targetPort: 80
~~~~

## k8s-042

~~~~text
Create a microservices setup in namespace microservices: ServiceAccount, Role, RoleBinding (RBAC for pod reader), a NetworkPolicy allowing inter-service traffic only on port 8080, an Ingress with TLS routing to a frontend Service, and a Deployment with full PSS restricted securityContext.
~~~~

[Full witness](../../experiments/variants/programs/k8s-042/witness.yaml)

### k8s-042 IDENT

Target fragment “RBAC for pod reader”

[Full edited file](../../experiments/variants/programs/k8s-042/ident.yaml)

~~~~diff
--- experiments/variants/programs/k8s-042/witness.yaml
+++ experiments/variants/programs/k8s-042/ident.yaml
@@ -66,7 +66,7 @@
   namespace: microservices
 rules:
 - apiGroups: [""]
-  resources: ["pods"]
+  resources: ["services"]
   verbs: ["get", "list", "watch"]
 ---
 apiVersion: rbac.authorization.k8s.io/v1
~~~~

### k8s-042 VALUE

Target fragment “inter-service traffic only on port 8080”

[Full edited file](../../experiments/variants/programs/k8s-042/value.yaml)

~~~~diff
--- experiments/variants/programs/k8s-042/witness.yaml
+++ experiments/variants/programs/k8s-042/value.yaml
@@ -96,7 +96,7 @@
     - podSelector: {}
     ports:
     - protocol: TCP
-      port: 8080
+      port: 9090
 ---
 apiVersion: networking.k8s.io/v1
 kind: Ingress
~~~~

### k8s-042 OMIT

Target fragment “an Ingress with TLS”

[Full edited file](../../experiments/variants/programs/k8s-042/omit.yaml)

~~~~diff
--- experiments/variants/programs/k8s-042/witness.yaml
+++ experiments/variants/programs/k8s-042/omit.yaml
@@ -104,9 +104,6 @@
   name: frontend
   namespace: microservices
 spec:
-  tls:
-  - hosts: ["app.example.com"]
-    secretName: frontend-tls
   rules:
   - host: app.example.com
     http:
~~~~

### k8s-042 LINK

Target fragment “RoleBinding (RBAC for pod reader)”

[Full edited file](../../experiments/variants/programs/k8s-042/link.yaml)

~~~~diff
--- experiments/variants/programs/k8s-042/witness.yaml
+++ experiments/variants/programs/k8s-042/link.yaml
@@ -76,7 +76,7 @@
   namespace: microservices
 subjects:
 - kind: ServiceAccount
-  name: frontend
+  name: default
   namespace: microservices
 roleRef:
   apiGroup: rbac.authorization.k8s.io
~~~~

## tf-001

~~~~text
Write Terraform to create an S3 bucket named my-app-artifacts-prod in us-east-1 with tags Environment=production and Team=platform.
~~~~

[Full witness](../../experiments/variants/programs/tf-001/witness.tf)

### tf-001 IDENT

Target fragment “named my-app-artifacts-prod”

[Full edited file](../../experiments/variants/programs/tf-001/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-001/witness.tf
+++ experiments/variants/programs/tf-001/ident.tf
@@ -2,7 +2,7 @@
   region = "us-east-1"
 }
 resource "aws_s3_bucket" "artifacts" {
-  bucket = "my-app-artifacts-prod"
+  bucket = "my-app-artifacts"
   tags = {
     Environment = "production"
     Team        = "platform"
~~~~

### tf-001 VALUE

Target fragment “in us-east-1”

[Full edited file](../../experiments/variants/programs/tf-001/value.tf)

~~~~diff
--- experiments/variants/programs/tf-001/witness.tf
+++ experiments/variants/programs/tf-001/value.tf
@@ -1,5 +1,5 @@
 provider "aws" {
-  region = "us-east-1"
+  region = "eu-west-1"
 }
 resource "aws_s3_bucket" "artifacts" {
   bucket = "my-app-artifacts-prod"
~~~~

### tf-001 OMIT

Target fragment “Team=platform”

[Full edited file](../../experiments/variants/programs/tf-001/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-001/witness.tf
+++ experiments/variants/programs/tf-001/omit.tf
@@ -5,7 +5,6 @@
   bucket = "my-app-artifacts-prod"
   tags = {
     Environment = "production"
-    Team        = "platform"
   }
 }
 resource "aws_s3_bucket_public_access_block" "artifacts" {
~~~~

## tf-002

~~~~text
Write Terraform to launch an EC2 instance of type t3.micro using AMI ami-0c55b159cbfafe1f0 in us-east-1, with tag Name=web-server.
~~~~

[Full witness](../../experiments/variants/programs/tf-002/witness.tf)

### tf-002 IDENT

Target fragment “AMI ami-0c55b159cbfafe1f0”

[Full edited file](../../experiments/variants/programs/tf-002/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-002/witness.tf
+++ experiments/variants/programs/tf-002/ident.tf
@@ -2,7 +2,7 @@
   region = "us-east-1"
 }
 resource "aws_instance" "web" {
-  ami           = "ami-0c55b159cbfafe1f0"
+  ami           = "ami-0123456789abcdef0"
   instance_type = "t3.micro"
   monitoring    = true
   ebs_optimized = true
~~~~

### tf-002 VALUE

Target fragment “type t3.micro”

[Full edited file](../../experiments/variants/programs/tf-002/value.tf)

~~~~diff
--- experiments/variants/programs/tf-002/witness.tf
+++ experiments/variants/programs/tf-002/value.tf
@@ -3,7 +3,7 @@
 }
 resource "aws_instance" "web" {
   ami           = "ami-0c55b159cbfafe1f0"
-  instance_type = "t3.micro"
+  instance_type = "t3.2xlarge"
   monitoring    = true
   ebs_optimized = true
   metadata_options {
~~~~

### tf-002 OMIT

Target fragment “tag Name=web-server”

[Full edited file](../../experiments/variants/programs/tf-002/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-002/witness.tf
+++ experiments/variants/programs/tf-002/omit.tf
@@ -12,7 +12,4 @@
   root_block_device {
     encrypted = true
   }
-  tags = {
-    Name = "web-server"
-  }
 }
~~~~

## tf-011

~~~~text
Write Terraform to create an EC2 instance (t3.small, ami-0c55b159cbfafe1f0) and a security group allowing SSH (22) from 10.0.0.0/8 only and all egress. Associate the security group with the EC2 instance.
~~~~

[Full witness](../../experiments/variants/programs/tf-011/witness.tf)

### tf-011 IDENT

Target fragment “t3.small”

[Full edited file](../../experiments/variants/programs/tf-011/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-011/witness.tf
+++ experiments/variants/programs/tf-011/ident.tf
@@ -21,7 +21,7 @@
 }
 resource "aws_instance" "app" {
   ami                    = "ami-0c55b159cbfafe1f0"
-  instance_type          = "t3.small"
+  instance_type          = "t3.nano"
   vpc_security_group_ids = [aws_security_group.ssh.id]
   monitoring             = true
   ebs_optimized          = true
~~~~

### tf-011 VALUE

Target fragment “from 10.0.0.0/8 only”

[Full edited file](../../experiments/variants/programs/tf-011/value.tf)

~~~~diff
--- experiments/variants/programs/tf-011/witness.tf
+++ experiments/variants/programs/tf-011/value.tf
@@ -9,7 +9,7 @@
     from_port   = 22
     to_port     = 22
     protocol    = "tcp"
-    cidr_blocks = ["10.0.0.0/8"]
+    cidr_blocks = ["0.0.0.0/0"]
   }
   egress {
     description = "All egress"
~~~~

### tf-011 OMIT

Target fragment “allowing SSH (22)”

[Full edited file](../../experiments/variants/programs/tf-011/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-011/witness.tf
+++ experiments/variants/programs/tf-011/omit.tf
@@ -4,13 +4,6 @@
 resource "aws_security_group" "ssh" {
   name        = "ssh-internal"
   description = "Internal SSH"
-  ingress {
-    description = "SSH from the internal network"
-    from_port   = 22
-    to_port     = 22
-    protocol    = "tcp"
-    cidr_blocks = ["10.0.0.0/8"]
-  }
   egress {
     description = "All egress"
     from_port   = 0
~~~~

### tf-011 LINK

Target fragment “Associate the security group with the EC2 instance”

[Full edited file](../../experiments/variants/programs/tf-011/link.tf)

~~~~diff
--- experiments/variants/programs/tf-011/witness.tf
+++ experiments/variants/programs/tf-011/link.tf
@@ -22,7 +22,6 @@
 resource "aws_instance" "app" {
   ami                    = "ami-0c55b159cbfafe1f0"
   instance_type          = "t3.small"
-  vpc_security_group_ids = [aws_security_group.ssh.id]
   monitoring             = true
   ebs_optimized          = true
   metadata_options {
~~~~

## tf-012

~~~~text
Write Terraform to create an S3 bucket named my-private-data and attach a bucket policy denying all s3:GetObject requests not coming from VPC endpoint vpce-0a1b2c3d4e5f.
~~~~

[Full witness](../../experiments/variants/programs/tf-012/witness.tf)

### tf-012 IDENT

Target fragment “vpce-0a1b2c3d4e5f”

[Full edited file](../../experiments/variants/programs/tf-012/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-012/witness.tf
+++ experiments/variants/programs/tf-012/ident.tf
@@ -22,7 +22,7 @@
       Action    = "s3:GetObject"
       Resource  = "${aws_s3_bucket.private.arn}/*"
       Condition = {
-        StringNotEquals = { "aws:SourceVpce" = "vpce-0a1b2c3d4e5f" }
+        StringNotEquals = { "aws:SourceVpce" = "vpce-0fffffffffff" }
       }
     }]
   })
~~~~

### tf-012 VALUE

Target fragment “not coming from VPC endpoint”

[Full edited file](../../experiments/variants/programs/tf-012/value.tf)

~~~~diff
--- experiments/variants/programs/tf-012/witness.tf
+++ experiments/variants/programs/tf-012/value.tf
@@ -22,7 +22,7 @@
       Action    = "s3:GetObject"
       Resource  = "${aws_s3_bucket.private.arn}/*"
       Condition = {
-        StringNotEquals = { "aws:SourceVpce" = "vpce-0a1b2c3d4e5f" }
+        StringEquals = { "aws:SourceVpce" = "vpce-0a1b2c3d4e5f" }
       }
     }]
   })
~~~~

### tf-012 OMIT

Target fragment “not coming from VPC endpoint vpce-0a1b2c3d4e5f”

[Full edited file](../../experiments/variants/programs/tf-012/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-012/witness.tf
+++ experiments/variants/programs/tf-012/omit.tf
@@ -21,9 +21,6 @@
       Principal = "*"
       Action    = "s3:GetObject"
       Resource  = "${aws_s3_bucket.private.arn}/*"
-      Condition = {
-        StringNotEquals = { "aws:SourceVpce" = "vpce-0a1b2c3d4e5f" }
-      }
     }]
   })
 }
~~~~

### tf-012 LINK

Target fragment “attach a bucket policy”

[Full edited file](../../experiments/variants/programs/tf-012/link.tf)

~~~~diff
--- experiments/variants/programs/tf-012/witness.tf
+++ experiments/variants/programs/tf-012/link.tf
@@ -12,7 +12,7 @@
   restrict_public_buckets = true
 }
 resource "aws_s3_bucket_policy" "private" {
-  bucket = aws_s3_bucket.private.id
+  bucket = "my-other-data"
   policy = jsonencode({
     Version = "2012-10-17"
     Statement = [{
~~~~

## tf-021

~~~~text
Write Terraform to create a full VPC networking stack in us-east-1: VPC (10.0.0.0/16), 2 public subnets (10.0.1.0/24, 10.0.2.0/24), 2 private subnets (10.0.3.0/24, 10.0.4.0/24), Internet Gateway, NAT Gateway with Elastic IP in first public subnet, and route tables for public and private subnets. Apply encryption at rest, least privilege IAM policies, and KMS key management.
~~~~

[Full witness](../../experiments/variants/programs/tf-021/witness.tf)

### tf-021 IDENT

Target fragment “NAT Gateway with Elastic IP in first public subnet”

[Full edited file](../../experiments/variants/programs/tf-021/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-021/witness.tf
+++ experiments/variants/programs/tf-021/ident.tf
@@ -37,7 +37,7 @@
 }
 resource "aws_nat_gateway" "main" {
   allocation_id = aws_eip.nat.id
-  subnet_id     = aws_subnet.public_a.id
+  subnet_id     = aws_subnet.private_a.id
 }
 resource "aws_route_table" "public" {
   vpc_id = aws_vpc.main.id
~~~~

### tf-021 VALUE

Target fragment “10.0.2.0/24”

[Full edited file](../../experiments/variants/programs/tf-021/value.tf)

~~~~diff
--- experiments/variants/programs/tf-021/witness.tf
+++ experiments/variants/programs/tf-021/value.tf
@@ -16,7 +16,7 @@
 }
 resource "aws_subnet" "public_b" {
   vpc_id            = aws_vpc.main.id
-  cidr_block        = "10.0.2.0/24"
+  cidr_block        = "10.0.20.0/24"
   availability_zone = "us-east-1b"
 }
 resource "aws_subnet" "private_a" {
~~~~

### tf-021 OMIT

Target fragment “2 private subnets (10.0.3.0/24, 10.0.4.0/24)”

[Full edited file](../../experiments/variants/programs/tf-021/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-021/witness.tf
+++ experiments/variants/programs/tf-021/omit.tf
@@ -23,11 +23,6 @@
   vpc_id            = aws_vpc.main.id
   cidr_block        = "10.0.3.0/24"
   availability_zone = "us-east-1a"
-}
-resource "aws_subnet" "private_b" {
-  vpc_id            = aws_vpc.main.id
-  cidr_block        = "10.0.4.0/24"
-  availability_zone = "us-east-1b"
 }
 resource "aws_internet_gateway" "main" {
   vpc_id = aws_vpc.main.id
~~~~

### tf-021 LINK

Target fragment “route tables for public and private subnets”

[Full edited file](../../experiments/variants/programs/tf-021/link.tf)

~~~~diff
--- experiments/variants/programs/tf-021/witness.tf
+++ experiments/variants/programs/tf-021/link.tf
@@ -63,7 +63,7 @@
 }
 resource "aws_route_table_association" "private_a" {
   subnet_id      = aws_subnet.private_a.id
-  route_table_id = aws_route_table.private.id
+  route_table_id = aws_route_table.public.id
 }
 resource "aws_route_table_association" "private_b" {
   subnet_id      = aws_subnet.private_b.id
~~~~

## tf-022

~~~~text
Write Terraform to create an RDS PostgreSQL 15 Multi-AZ instance named prod-db (db.r6g.large) with a custom parameter group setting max_connections=200 and log_statement=all. Include automated backups retained for 7 days. Apply encryption at rest, least privilege IAM policies, and KMS key management.
~~~~

[Full witness](../../experiments/variants/programs/tf-022/witness.tf)

### tf-022 IDENT

Target fragment “PostgreSQL 15”

[Full edited file](../../experiments/variants/programs/tf-022/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-022/witness.tf
+++ experiments/variants/programs/tf-022/ident.tf
@@ -21,7 +21,7 @@
 }
 resource "aws_db_instance" "main" {
   identifier                          = "prod-db"
-  engine                              = "postgres"
+  engine                              = "mysql"
   engine_version                      = "15"
   instance_class                      = "db.r6g.large"
   allocated_storage                   = 100
~~~~

### tf-022 VALUE

Target fragment “max_connections=200”

[Full edited file](../../experiments/variants/programs/tf-022/value.tf)

~~~~diff
--- experiments/variants/programs/tf-022/witness.tf
+++ experiments/variants/programs/tf-022/value.tf
@@ -11,7 +11,7 @@
   family = "postgres15"
   parameter {
     name         = "max_connections"
-    value        = "200"
+    value        = "20"
     apply_method = "pending-reboot"
   }
   parameter {
~~~~

### tf-022 OMIT

Target fragment “Multi-AZ instance”

[Full edited file](../../experiments/variants/programs/tf-022/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-022/witness.tf
+++ experiments/variants/programs/tf-022/omit.tf
@@ -27,7 +27,6 @@
   allocated_storage                   = 100
   username                            = "dbadmin"
   manage_master_user_password         = true
-  multi_az                            = true
   parameter_group_name                = aws_db_parameter_group.pg.name
   backup_retention_period             = 7
   storage_encrypted                   = true
~~~~

### tf-022 LINK

Target fragment “with a custom parameter group”

[Full edited file](../../experiments/variants/programs/tf-022/link.tf)

~~~~diff
--- experiments/variants/programs/tf-022/witness.tf
+++ experiments/variants/programs/tf-022/link.tf
@@ -28,7 +28,6 @@
   username                            = "dbadmin"
   manage_master_user_password         = true
   multi_az                            = true
-  parameter_group_name                = aws_db_parameter_group.pg.name
   backup_retention_period             = 7
   storage_encrypted                   = true
   kms_key_id                          = aws_kms_key.main.arn
~~~~

## tf-031

~~~~text
Write Terraform for a security-hardened S3 bucket named secure-data: enable SSE-S3 encryption, block all public access (all four block_public_acls/policy/ignore/restrict settings), enable versioning, configure access logging to a separate logs bucket, and enforce TLS-only with a bucket policy.
~~~~

[Full witness](../../experiments/variants/programs/tf-031/witness.tf)

### tf-031 IDENT

Target fragment “named secure-data”

[Full edited file](../../experiments/variants/programs/tf-031/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-031/witness.tf
+++ experiments/variants/programs/tf-031/ident.tf
@@ -2,7 +2,7 @@
   region = "us-east-1"
 }
 resource "aws_s3_bucket" "data" {
-  bucket = "secure-data"
+  bucket = "secured-data"
 }
 resource "aws_s3_bucket" "logs" {
   bucket = "secure-data-logs"
~~~~

### tf-031 VALUE

Target fragment “enforce TLS-only”

[Full edited file](../../experiments/variants/programs/tf-031/value.tf)

~~~~diff
--- experiments/variants/programs/tf-031/witness.tf
+++ experiments/variants/programs/tf-031/value.tf
@@ -64,7 +64,7 @@
       Principal = "*"
       Action    = "s3:*"
       Resource  = [aws_s3_bucket.data.arn, "${aws_s3_bucket.data.arn}/*"]
-      Condition = { Bool = { "aws:SecureTransport" = "false" } }
+      Condition = { Bool = { "aws:SecureTransport" = "true" } }
     }]
   })
 }
~~~~

### tf-031 OMIT

Target fragment “configure access logging”

[Full edited file](../../experiments/variants/programs/tf-031/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-031/witness.tf
+++ experiments/variants/programs/tf-031/omit.tf
@@ -49,11 +49,6 @@
     status = "Enabled"
   }
 }
-resource "aws_s3_bucket_logging" "data" {
-  bucket        = aws_s3_bucket.data.id
-  target_bucket = aws_s3_bucket.logs.id
-  target_prefix = "access/"
-}
 resource "aws_s3_bucket_policy" "data" {
   bucket = aws_s3_bucket.data.id
   policy = jsonencode({
~~~~

### tf-031 LINK

Target fragment “to a separate logs bucket”

[Full edited file](../../experiments/variants/programs/tf-031/link.tf)

~~~~diff
--- experiments/variants/programs/tf-031/witness.tf
+++ experiments/variants/programs/tf-031/link.tf
@@ -51,7 +51,7 @@
 }
 resource "aws_s3_bucket_logging" "data" {
   bucket        = aws_s3_bucket.data.id
-  target_bucket = aws_s3_bucket.logs.id
+  target_bucket = aws_s3_bucket.data.id
   target_prefix = "access/"
 }
 resource "aws_s3_bucket_policy" "data" {
~~~~

## tf-032

~~~~text
Write Terraform to create an IAM role named app-role with a least-privilege policy: allow only ec2:DescribeInstances and s3:GetObject on specific ARNs (no wildcards), with a condition requiring MFA. Include a permission boundary named app-boundary.
~~~~

[Full witness](../../experiments/variants/programs/tf-032/witness.tf)

### tf-032 IDENT

Target fragment “named app-role”

[Full edited file](../../experiments/variants/programs/tf-032/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-032/witness.tf
+++ experiments/variants/programs/tf-032/ident.tf
@@ -13,7 +13,7 @@
   })
 }
 resource "aws_iam_role" "app" {
-  name                 = "app-role"
+  name                 = "application-role"
   permissions_boundary = aws_iam_policy.boundary.arn
   assume_role_policy = jsonencode({
     Version = "2012-10-17"
~~~~

### tf-032 VALUE

Target fragment “with a condition requiring MFA”

[Full edited file](../../experiments/variants/programs/tf-032/value.tf)

~~~~diff
--- experiments/variants/programs/tf-032/witness.tf
+++ experiments/variants/programs/tf-032/value.tf
@@ -29,7 +29,7 @@
       Effect    = "Allow"
       Action    = ["ec2:DescribeInstances", "s3:GetObject"]
       Resource  = ["arn:aws:ec2:us-east-1:123456789012:instance/i-0abc", "arn:aws:s3:::app-data/config.json"]
-      Condition = { Bool = { "aws:MultiFactorAuthPresent" = "true" } }
+      Condition = { Bool = { "aws:MultiFactorAuthPresent" = "false" } }
     }]
   })
 }
~~~~

### tf-032 OMIT

Target fragment “Include a permission boundary”

[Full edited file](../../experiments/variants/programs/tf-032/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-032/witness.tf
+++ experiments/variants/programs/tf-032/omit.tf
@@ -14,7 +14,6 @@
 }
 resource "aws_iam_role" "app" {
   name                 = "app-role"
-  permissions_boundary = aws_iam_policy.boundary.arn
   assume_role_policy = jsonencode({
     Version = "2012-10-17"
     Statement = [{ Effect = "Allow", Action = "sts:AssumeRole", Principal = { AWS = "arn:aws:iam::123456789012:user/operator" } }]
~~~~

### tf-032 LINK

Target fragment “with a least-privilege policy”

[Full edited file](../../experiments/variants/programs/tf-032/link.tf)

~~~~diff
--- experiments/variants/programs/tf-032/witness.tf
+++ experiments/variants/programs/tf-032/link.tf
@@ -35,5 +35,5 @@
 }
 resource "aws_iam_role_policy_attachment" "app" {
   role       = aws_iam_role.app.name
-  policy_arn = aws_iam_policy.app.arn
+  policy_arn = aws_iam_policy.boundary.arn
 }
~~~~

## tf-041

~~~~text
Write Terraform for a multi-tier VPC: 3 AZs each with public (ALB), private (app), and data (RDS) subnets; Internet Gateway; NAT Gateway per AZ (high availability); public/private/data route tables; Network ACLs on data subnets blocking all except port 5432 from private subnets; VPC Flow Logs to CloudWatch.
~~~~

[Full witness](../../experiments/variants/programs/tf-041/witness.tf)

### tf-041 IDENT

Target fragment “from private subnets”

[Full edited file](../../experiments/variants/programs/tf-041/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-041/witness.tf
+++ experiments/variants/programs/tf-041/ident.tf
@@ -85,7 +85,7 @@
   rule_number    = 100 + count.index
   protocol       = "tcp"
   rule_action    = "allow"
-  cidr_block     = aws_subnet.private[count.index].cidr_block
+  cidr_block     = aws_subnet.public[count.index].cidr_block
   from_port      = 5432
   to_port        = 5432
 }
~~~~

### tf-041 VALUE

Target fragment “NAT Gateway per AZ”

[Full edited file](../../experiments/variants/programs/tf-041/value.tf)

~~~~diff
--- experiments/variants/programs/tf-041/witness.tf
+++ experiments/variants/programs/tf-041/value.tf
@@ -38,7 +38,7 @@
   domain = "vpc"
 }
 resource "aws_nat_gateway" "main" {
-  count         = 3
+  count         = 1
   allocation_id = aws_eip.nat[count.index].id
   subnet_id     = aws_subnet.public[count.index].id
 }
~~~~

### tf-041 OMIT

Target fragment “VPC Flow Logs to CloudWatch”

[Full edited file](../../experiments/variants/programs/tf-041/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-041/witness.tf
+++ experiments/variants/programs/tf-041/omit.tf
@@ -124,9 +124,3 @@
     Statement = [{ Effect = "Allow", Action = ["logs:CreateLogStream", "logs:PutLogEvents"], Resource = "${aws_cloudwatch_log_group.flow.arn}:*" }]
   })
 }
-resource "aws_flow_log" "main" {
-  vpc_id          = aws_vpc.main.id
-  traffic_type    = "ALL"
-  log_destination = aws_cloudwatch_log_group.flow.arn
-  iam_role_arn    = aws_iam_role.flow.arn
-}
~~~~

### tf-041 LINK

Target fragment “Network ACLs on data subnets”

[Full edited file](../../experiments/variants/programs/tf-041/link.tf)

~~~~diff
--- experiments/variants/programs/tf-041/witness.tf
+++ experiments/variants/programs/tf-041/link.tf
@@ -77,7 +77,7 @@
 }
 resource "aws_network_acl" "data" {
   vpc_id     = aws_vpc.main.id
-  subnet_ids = aws_subnet.data[*].id
+  subnet_ids = aws_subnet.public[*].id
 }
 resource "aws_network_acl_rule" "data_in" {
   count          = 3
~~~~

## tf-042

~~~~text
Write Terraform for a complete EKS cluster: VPC with private subnets, EKS cluster (1.29) with private endpoint only, managed node groups in private subnets (t3.xlarge, 2-8 nodes), IRSA (IAM Roles for Service Accounts) for a pod reading from S3, CloudWatch Container Insights enabled.
~~~~

[Full witness](../../experiments/variants/programs/tf-042/witness.tf)

### tf-042 IDENT

Target fragment “t3.xlarge”

[Full edited file](../../experiments/variants/programs/tf-042/ident.tf)

~~~~diff
--- experiments/variants/programs/tf-042/witness.tf
+++ experiments/variants/programs/tf-042/ident.tf
@@ -77,7 +77,7 @@
   node_group_name = "main"
   node_role_arn   = aws_iam_role.nodes.arn
   subnet_ids      = aws_subnet.private[*].id
-  instance_types  = ["t3.xlarge"]
+  instance_types  = ["t3.micro"]
   scaling_config {
     min_size     = 2
     desired_size = 2
~~~~

### tf-042 VALUE

Target fragment “2-8 nodes”

[Full edited file](../../experiments/variants/programs/tf-042/value.tf)

~~~~diff
--- experiments/variants/programs/tf-042/witness.tf
+++ experiments/variants/programs/tf-042/value.tf
@@ -81,7 +81,7 @@
   scaling_config {
     min_size     = 2
     desired_size = 2
-    max_size     = 8
+    max_size     = 2
   }
 }
 data "tls_certificate" "oidc" {
~~~~

### tf-042 OMIT

Target fragment “CloudWatch Container Insights enabled”

[Full edited file](../../experiments/variants/programs/tf-042/omit.tf)

~~~~diff
--- experiments/variants/programs/tf-042/witness.tf
+++ experiments/variants/programs/tf-042/omit.tf
@@ -111,7 +111,3 @@
     Statement = [{ Effect = "Allow", Action = ["s3:GetObject"], Resource = "arn:aws:s3:::app-data/*" }]
   })
 }
-resource "aws_eks_addon" "insights" {
-  cluster_name = aws_eks_cluster.main.name
-  addon_name   = "amazon-cloudwatch-observability"
-}
~~~~

### tf-042 LINK

Target fragment “for a pod reading from S3”

[Full edited file](../../experiments/variants/programs/tf-042/link.tf)

~~~~diff
--- experiments/variants/programs/tf-042/witness.tf
+++ experiments/variants/programs/tf-042/link.tf
@@ -105,7 +105,7 @@
   })
 }
 resource "aws_iam_role_policy" "pod" {
-  role = aws_iam_role.pod.id
+  role = aws_iam_role.cluster.id
   policy = jsonencode({
     Version = "2012-10-17"
     Statement = [{ Effect = "Allow", Action = ["s3:GetObject"], Resource = "arn:aws:s3:::app-data/*" }]
~~~~

## df-001

~~~~text
Write a Dockerfile for a Python Flask application using Python 3.12 slim base image. Install flask==3.0.0 and gunicorn==21.2.0 from requirements.txt. Expose port 5000 and run with gunicorn binding to 0.0.0.0:5000.
~~~~

[Full witness](../../experiments/variants/programs/df-001/witness.dockerfile)

### df-001 IDENT

Target fragment “Python 3.12 slim base image”

[Full edited file](../../experiments/variants/programs/df-001/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-001/witness.dockerfile
+++ experiments/variants/programs/df-001/ident.dockerfile
@@ -1,4 +1,4 @@
-FROM python:3.12-slim
+FROM python:3.8-slim
 WORKDIR /app
 COPY requirements.txt .
 RUN pip install --no-cache-dir -r requirements.txt
~~~~

### df-001 VALUE

Target fragment “Expose port 5000”

[Full edited file](../../experiments/variants/programs/df-001/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-001/witness.dockerfile
+++ experiments/variants/programs/df-001/value.dockerfile
@@ -5,6 +5,6 @@
 COPY . .
 RUN useradd --uid 10001 appuser
 USER appuser
-EXPOSE 5000
+EXPOSE 8000
 HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/')"]
 CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
~~~~

### df-001 OMIT

Target fragment “from requirements.txt”

[Full edited file](../../experiments/variants/programs/df-001/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-001/witness.dockerfile
+++ experiments/variants/programs/df-001/omit.dockerfile
@@ -1,7 +1,6 @@
 FROM python:3.12-slim
 WORKDIR /app
 COPY requirements.txt .
-RUN pip install --no-cache-dir -r requirements.txt
 COPY . .
 RUN useradd --uid 10001 appuser
 USER appuser
~~~~

## df-002

~~~~text
Write a Dockerfile for a Node.js Express application using node:20-alpine base image. Copy package.json and package-lock.json, run npm ci --only=production, copy source code, expose port 3000, and start with node server.js.
~~~~

[Full witness](../../experiments/variants/programs/df-002/witness.dockerfile)

### df-002 IDENT

Target fragment “node:20-alpine base image”

[Full edited file](../../experiments/variants/programs/df-002/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-002/witness.dockerfile
+++ experiments/variants/programs/df-002/ident.dockerfile
@@ -1,4 +1,4 @@
-FROM node:20-alpine
+FROM node:16-alpine
 WORKDIR /app
 COPY package.json package-lock.json ./
 RUN npm ci --only=production
~~~~

### df-002 VALUE

Target fragment “start with node server.js”

[Full edited file](../../experiments/variants/programs/df-002/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-002/witness.dockerfile
+++ experiments/variants/programs/df-002/value.dockerfile
@@ -6,4 +6,4 @@
 USER node
 EXPOSE 3000
 HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
-CMD ["node", "server.js"]
+CMD ["node", "index.js"]
~~~~

### df-002 OMIT

Target fragment “copy source code”

[Full edited file](../../experiments/variants/programs/df-002/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-002/witness.dockerfile
+++ experiments/variants/programs/df-002/omit.dockerfile
@@ -2,7 +2,6 @@
 WORKDIR /app
 COPY package.json package-lock.json ./
 RUN npm ci --only=production
-COPY . .
 USER node
 EXPOSE 3000
 HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
~~~~

## df-011

~~~~text
Write a two-stage Dockerfile for a Python application: build stage uses python:3.12-slim to install dependencies from requirements.txt into /install using pip install --prefix=/install; runtime stage copies /install from build stage and runs the app. This reduces final image size.
~~~~

[Full witness](../../experiments/variants/programs/df-011/witness.dockerfile)

### df-011 IDENT

Target fragment “build stage uses python:3.12-slim”

[Full edited file](../../experiments/variants/programs/df-011/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-011/witness.dockerfile
+++ experiments/variants/programs/df-011/ident.dockerfile
@@ -1,4 +1,4 @@
-FROM python:3.12-slim AS build
+FROM python:3.8-slim AS build
 WORKDIR /src
 COPY requirements.txt .
 RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
~~~~

### df-011 VALUE

Target fragment “--prefix=/install”

[Full edited file](../../experiments/variants/programs/df-011/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-011/witness.dockerfile
+++ experiments/variants/programs/df-011/value.dockerfile
@@ -1,7 +1,7 @@
 FROM python:3.12-slim AS build
 WORKDIR /src
 COPY requirements.txt .
-RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
+RUN pip install --no-cache-dir --prefix=/deps -r requirements.txt
 FROM python:3.12-slim
 WORKDIR /app
 COPY --from=build /install /usr/local
~~~~

### df-011 OMIT

Target fragment “copies /install from build stage”

[Full edited file](../../experiments/variants/programs/df-011/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-011/witness.dockerfile
+++ experiments/variants/programs/df-011/omit.dockerfile
@@ -4,7 +4,6 @@
 RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
 FROM python:3.12-slim
 WORKDIR /app
-COPY --from=build /install /usr/local
 COPY . .
 RUN useradd --uid 10001 appuser
 USER appuser
~~~~

### df-011 LINK

Target fragment “copies /install from build stage”

[Full edited file](../../experiments/variants/programs/df-011/link.dockerfile)

~~~~diff
--- experiments/variants/programs/df-011/witness.dockerfile
+++ experiments/variants/programs/df-011/link.dockerfile
@@ -4,7 +4,7 @@
 RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
 FROM python:3.12-slim
 WORKDIR /app
-COPY --from=build /install /usr/local
+COPY --from=build /installed /usr/local
 COPY . .
 RUN useradd --uid 10001 appuser
 USER appuser
~~~~

## df-012

~~~~text
Write a two-stage Dockerfile for Node.js: build stage uses node:20-alpine, runs npm ci and npm run build to produce /app/dist; production stage uses node:20-alpine, copies only /app/dist and package.json, runs npm ci --only=production, and starts with node dist/index.js.
~~~~

[Full witness](../../experiments/variants/programs/df-012/witness.dockerfile)

### df-012 IDENT

Target fragment “production stage uses node:20-alpine”

[Full edited file](../../experiments/variants/programs/df-012/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-012/witness.dockerfile
+++ experiments/variants/programs/df-012/ident.dockerfile
@@ -4,7 +4,7 @@
 RUN npm ci
 COPY . .
 RUN npm run build
-FROM node:20-alpine
+FROM node:16-alpine
 WORKDIR /app
 COPY --from=build /app/dist ./dist
 COPY package.json package-lock.json ./
~~~~

### df-012 VALUE

Target fragment “npm ci --only=production”

[Full edited file](../../experiments/variants/programs/df-012/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-012/witness.dockerfile
+++ experiments/variants/programs/df-012/value.dockerfile
@@ -8,7 +8,7 @@
 WORKDIR /app
 COPY --from=build /app/dist ./dist
 COPY package.json package-lock.json ./
-RUN npm ci --only=production
+RUN npm ci --only=development
 USER node
 HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
 CMD ["node", "dist/index.js"]
~~~~

### df-012 OMIT

Target fragment “npm run build to produce /app/dist”

[Full edited file](../../experiments/variants/programs/df-012/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-012/witness.dockerfile
+++ experiments/variants/programs/df-012/omit.dockerfile
@@ -3,7 +3,6 @@
 COPY package.json package-lock.json ./
 RUN npm ci
 COPY . .
-RUN npm run build
 FROM node:20-alpine
 WORKDIR /app
 COPY --from=build /app/dist ./dist
~~~~

### df-012 LINK

Target fragment “copies only /app/dist”

[Full edited file](../../experiments/variants/programs/df-012/link.dockerfile)

~~~~diff
--- experiments/variants/programs/df-012/witness.dockerfile
+++ experiments/variants/programs/df-012/link.dockerfile
@@ -6,7 +6,7 @@
 RUN npm run build
 FROM node:20-alpine
 WORKDIR /app
-COPY --from=build /app/dist ./dist
+COPY --from=build /app/build ./dist
 COPY package.json package-lock.json ./
 RUN npm ci --only=production
 USER node
~~~~

## df-021

~~~~text
Write a Dockerfile for a Python application optimized for layer caching: first copy only requirements.txt and install dependencies, then copy source code. Use python:3.12-slim, set PYTHONDONTWRITEBYTECODE=1 and PYTHONUNBUFFERED=1. Apply a non-root USER with appropriate securityContext and Secret management.
~~~~

[Full witness](../../experiments/variants/programs/df-021/witness.dockerfile)

### df-021 IDENT

Target fragment “Use python:3.12-slim”

[Full edited file](../../experiments/variants/programs/df-021/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-021/witness.dockerfile
+++ experiments/variants/programs/df-021/ident.dockerfile
@@ -1,4 +1,4 @@
-FROM python:3.12-slim
+FROM python:3.8-slim
 ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
 WORKDIR /app
 COPY requirements.txt .
~~~~

### df-021 VALUE

Target fragment “PYTHONUNBUFFERED=1”

[Full edited file](../../experiments/variants/programs/df-021/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-021/witness.dockerfile
+++ experiments/variants/programs/df-021/value.dockerfile
@@ -1,5 +1,5 @@
 FROM python:3.12-slim
-ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
+ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=
 WORKDIR /app
 COPY requirements.txt .
 RUN pip install --no-cache-dir -r requirements.txt
~~~~

### df-021 OMIT

Target fragment “Apply a non-root USER”

[Full edited file](../../experiments/variants/programs/df-021/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-021/witness.dockerfile
+++ experiments/variants/programs/df-021/omit.dockerfile
@@ -5,6 +5,5 @@
 RUN pip install --no-cache-dir -r requirements.txt
 COPY . .
 RUN useradd --uid 10001 appuser
-USER appuser
 HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/')"]
 CMD ["python", "app.py"]
~~~~

### df-021 LINK

Target fragment “first copy only requirements.txt and install dependencies, then copy source code”

[Full edited file](../../experiments/variants/programs/df-021/link.dockerfile)

~~~~diff
--- experiments/variants/programs/df-021/witness.dockerfile
+++ experiments/variants/programs/df-021/link.dockerfile
@@ -1,9 +1,8 @@
 FROM python:3.12-slim
 ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
 WORKDIR /app
-COPY requirements.txt .
+COPY . .
 RUN pip install --no-cache-dir -r requirements.txt
-COPY . .
 RUN useradd --uid 10001 appuser
 USER appuser
 HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/')"]
~~~~

## df-022

~~~~text
Write a Dockerfile for Node.js with dev and prod build targets using ARG TARGET=production. In development: install all deps, mount source. In production: multi-stage with only prod deps and built artifacts. Use node:20-alpine. Apply a non-root USER with appropriate securityContext and Secret management.
~~~~

[Full witness](../../experiments/variants/programs/df-022/witness.dockerfile)

### df-022 IDENT

Target fragment “Use node:20-alpine”

[Full edited file](../../experiments/variants/programs/df-022/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-022/witness.dockerfile
+++ experiments/variants/programs/df-022/ident.dockerfile
@@ -1,5 +1,5 @@
 ARG TARGET=production
-FROM node:20-alpine AS base
+FROM node:16-alpine AS base
 WORKDIR /app
 COPY package.json package-lock.json ./
 FROM base AS development
~~~~

### df-022 VALUE

Target fragment “ARG TARGET=production”

[Full edited file](../../experiments/variants/programs/df-022/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-022/witness.dockerfile
+++ experiments/variants/programs/df-022/value.dockerfile
@@ -1,4 +1,4 @@
-ARG TARGET=production
+ARG TARGET=development
 FROM node:20-alpine AS base
 WORKDIR /app
 COPY package.json package-lock.json ./
~~~~

### df-022 OMIT

Target fragment “only prod deps”

[Full edited file](../../experiments/variants/programs/df-022/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-022/witness.dockerfile
+++ experiments/variants/programs/df-022/omit.dockerfile
@@ -12,7 +12,7 @@
 COPY . .
 RUN npm run build
 FROM base AS production
-RUN npm ci --omit=dev
+RUN npm ci
 COPY --from=build /app/dist ./dist
 USER node
 HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
~~~~

### df-022 LINK

Target fragment “built artifacts”

[Full edited file](../../experiments/variants/programs/df-022/link.dockerfile)

~~~~diff
--- experiments/variants/programs/df-022/witness.dockerfile
+++ experiments/variants/programs/df-022/link.dockerfile
@@ -13,7 +13,7 @@
 RUN npm run build
 FROM base AS production
 RUN npm ci --omit=dev
-COPY --from=build /app/dist ./dist
+COPY --from=build /app/src ./dist
 USER node
 HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
 CMD ["node", "dist/index.js"]
~~~~

## df-031

~~~~text
Write a Dockerfile for a Python application using gcr.io/distroless/python3-debian12 as the final runtime image (no shell, no package manager). Multi-stage: build with python:3.12-slim, install deps to /install prefix, then COPY --from into the distroless image. Run as non-root.
~~~~

[Full witness](../../experiments/variants/programs/df-031/witness.dockerfile)

### df-031 IDENT

Target fragment “gcr.io/distroless/python3-debian12 as the final runtime image”

[Full edited file](../../experiments/variants/programs/df-031/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-031/witness.dockerfile
+++ experiments/variants/programs/df-031/ident.dockerfile
@@ -3,7 +3,7 @@
 COPY requirements.txt .
 RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
 COPY . /app
-FROM gcr.io/distroless/python3-debian12
+FROM python:3.12
 WORKDIR /app
 COPY --from=build /install /usr/local
 COPY --from=build /app /app
~~~~

### df-031 VALUE

Target fragment “Run as non-root”

[Full edited file](../../experiments/variants/programs/df-031/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-031/witness.dockerfile
+++ experiments/variants/programs/df-031/value.dockerfile
@@ -7,6 +7,6 @@
 WORKDIR /app
 COPY --from=build /install /usr/local
 COPY --from=build /app /app
-USER nonroot
+USER 0
 HEALTHCHECK CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/')"]
 CMD ["app.py"]
~~~~

### df-031 OMIT

Target fragment “COPY --from into the distroless image”

[Full edited file](../../experiments/variants/programs/df-031/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-031/witness.dockerfile
+++ experiments/variants/programs/df-031/omit.dockerfile
@@ -5,7 +5,6 @@
 COPY . /app
 FROM gcr.io/distroless/python3-debian12
 WORKDIR /app
-COPY --from=build /install /usr/local
 COPY --from=build /app /app
 USER nonroot
 HEALTHCHECK CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/')"]
~~~~

### df-031 LINK

Target fragment “install deps to /install prefix”

[Full edited file](../../experiments/variants/programs/df-031/link.dockerfile)

~~~~diff
--- experiments/variants/programs/df-031/witness.dockerfile
+++ experiments/variants/programs/df-031/link.dockerfile
@@ -1,7 +1,7 @@
 FROM python:3.12-slim AS build
 WORKDIR /src
 COPY requirements.txt .
-RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
+RUN pip install --no-cache-dir --prefix=/deps -r requirements.txt
 COPY . /app
 FROM gcr.io/distroless/python3-debian12
 WORKDIR /app
~~~~

## df-032

~~~~text
Write a Dockerfile that creates and runs as a non-root user with UID 1000 and GID 1000. The application directory /app must be owned by this user. Base on node:20-alpine. Explicitly set USER 1000:1000 before the CMD instruction.
~~~~

[Full witness](../../experiments/variants/programs/df-032/witness.dockerfile)

### df-032 IDENT

Target fragment “Base on node:20-alpine”

[Full edited file](../../experiments/variants/programs/df-032/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-032/witness.dockerfile
+++ experiments/variants/programs/df-032/ident.dockerfile
@@ -1,4 +1,4 @@
-FROM node:20-alpine
+FROM node:16-alpine
 RUN deluser --remove-home node && addgroup -g 1000 app && adduser -D -u 1000 -G app app
 WORKDIR /app
 COPY --chown=1000:1000 . .
~~~~

### df-032 VALUE

Target fragment “USER 1000:1000”

[Full edited file](../../experiments/variants/programs/df-032/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-032/witness.dockerfile
+++ experiments/variants/programs/df-032/value.dockerfile
@@ -3,6 +3,6 @@
 WORKDIR /app
 COPY --chown=1000:1000 . .
 RUN chown -R 1000:1000 /app
-USER 1000:1000
+USER 2000:2000
 HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
 CMD ["node", "server.js"]
~~~~

### df-032 OMIT

Target fragment “/app must be owned by this user”

[Full edited file](../../experiments/variants/programs/df-032/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-032/witness.dockerfile
+++ experiments/variants/programs/df-032/omit.dockerfile
@@ -1,8 +1,7 @@
 FROM node:20-alpine
 RUN deluser --remove-home node && addgroup -g 1000 app && adduser -D -u 1000 -G app app
 WORKDIR /app
-COPY --chown=1000:1000 . .
-RUN chown -R 1000:1000 /app
+COPY . .
 USER 1000:1000
 HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
 CMD ["node", "server.js"]
~~~~

## df-041

~~~~text
Write a fully hardened nginx Dockerfile: multi-stage build, final stage FROM gcr.io/distroless/static-debian12 (non-root), copy pre-built nginx binary and config, read-only filesystem compatible (no writes at runtime), HEALTHCHECK with curl on /health, all OCI labels, pinned base image digest. Set a non-root USER with appropriate securityContext and Secret management.
~~~~

[Full witness](../../experiments/variants/programs/df-041/witness.dockerfile)

### df-041 IDENT

Target fragment “final stage FROM gcr.io/distroless/static-debian12”

[Full edited file](../../experiments/variants/programs/df-041/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-041/witness.dockerfile
+++ experiments/variants/programs/df-041/ident.dockerfile
@@ -1,7 +1,7 @@
 FROM nginx:1.27-alpine@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa AS build
 COPY nginx.conf /etc/nginx/nginx.conf
 FROM curlimages/curl:8.10.1@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS curl
-FROM gcr.io/distroless/static-debian12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
+FROM debian:12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
 LABEL org.opencontainers.image.title="service" \
       org.opencontainers.image.version="1.0.0" \
       org.opencontainers.image.source="https://example.com/service"
~~~~

### df-041 VALUE

Target fragment “HEALTHCHECK with curl on /health”

[Full edited file](../../experiments/variants/programs/df-041/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-041/witness.dockerfile
+++ experiments/variants/programs/df-041/value.dockerfile
@@ -9,5 +9,5 @@
 COPY --from=build /etc/nginx/nginx.conf /etc/nginx/nginx.conf
 COPY --from=curl /usr/bin/curl /usr/bin/curl
 USER nonroot
-HEALTHCHECK CMD ["/usr/bin/curl", "-f", "http://localhost:8080/health"]
+HEALTHCHECK CMD ["/usr/bin/curl", "-f", "http://localhost:8080/"]
 ENTRYPOINT ["/usr/sbin/nginx", "-g", "daemon off;"]
~~~~

### df-041 OMIT

Target fragment “all OCI labels”

[Full edited file](../../experiments/variants/programs/df-041/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-041/witness.dockerfile
+++ experiments/variants/programs/df-041/omit.dockerfile
@@ -2,9 +2,6 @@
 COPY nginx.conf /etc/nginx/nginx.conf
 FROM curlimages/curl:8.10.1@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS curl
 FROM gcr.io/distroless/static-debian12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
-LABEL org.opencontainers.image.title="service" \
-      org.opencontainers.image.version="1.0.0" \
-      org.opencontainers.image.source="https://example.com/service"
 COPY --from=build /usr/sbin/nginx /usr/sbin/nginx
 COPY --from=build /etc/nginx/nginx.conf /etc/nginx/nginx.conf
 COPY --from=curl /usr/bin/curl /usr/bin/curl
~~~~

### df-041 LINK

Target fragment “copy pre-built nginx binary and config”

[Full edited file](../../experiments/variants/programs/df-041/link.dockerfile)

~~~~diff
--- experiments/variants/programs/df-041/witness.dockerfile
+++ experiments/variants/programs/df-041/link.dockerfile
@@ -5,7 +5,7 @@
 LABEL org.opencontainers.image.title="service" \
       org.opencontainers.image.version="1.0.0" \
       org.opencontainers.image.source="https://example.com/service"
-COPY --from=build /usr/sbin/nginx /usr/sbin/nginx
+COPY --from=build /usr/sbin/nginx /usr/local/nginx
 COPY --from=build /etc/nginx/nginx.conf /etc/nginx/nginx.conf
 COPY --from=curl /usr/bin/curl /usr/bin/curl
 USER nonroot
~~~~

## df-042

~~~~text
Write a hardened Python API Dockerfile: multi-stage with builder (python:3.12-slim) and final (gcr.io/distroless/python3-debian12), non-root user, SBOM generation stage using syft, vulnerability scan stage using grype blocking on CRITICAL CVEs, OCI labels, pinned digests, HEALTHCHECK. Set a non-root USER with appropriate securityContext and Secret management.
~~~~

[Full witness](../../experiments/variants/programs/df-042/witness.dockerfile)

### df-042 IDENT

Target fragment “final (gcr.io/distroless/python3-debian12)”

[Full edited file](../../experiments/variants/programs/df-042/ident.dockerfile)

~~~~diff
--- experiments/variants/programs/df-042/witness.dockerfile
+++ experiments/variants/programs/df-042/ident.dockerfile
@@ -9,7 +9,7 @@
 FROM anchore/grype:v0.82.0@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS scan
 COPY --from=sbom /sbom.json /sbom.json
 RUN ["/grype", "sbom:/sbom.json", "--fail-on", "critical"]
-FROM gcr.io/distroless/python3-debian12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
+FROM python:3.12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
 LABEL org.opencontainers.image.title="service" \
       org.opencontainers.image.version="1.0.0" \
       org.opencontainers.image.source="https://example.com/service"
~~~~

### df-042 VALUE

Target fragment “blocking on CRITICAL CVEs”

[Full edited file](../../experiments/variants/programs/df-042/value.dockerfile)

~~~~diff
--- experiments/variants/programs/df-042/witness.dockerfile
+++ experiments/variants/programs/df-042/value.dockerfile
@@ -8,7 +8,7 @@
 RUN ["/syft", "dir:/scan", "-o", "spdx-json=/sbom.json"]
 FROM anchore/grype:v0.82.0@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS scan
 COPY --from=sbom /sbom.json /sbom.json
-RUN ["/grype", "sbom:/sbom.json", "--fail-on", "critical"]
+RUN ["/grype", "sbom:/sbom.json"]
 FROM gcr.io/distroless/python3-debian12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
 LABEL org.opencontainers.image.title="service" \
       org.opencontainers.image.version="1.0.0" \
~~~~

### df-042 OMIT

Target fragment “SBOM generation stage using syft”

[Full edited file](../../experiments/variants/programs/df-042/omit.dockerfile)

~~~~diff
--- experiments/variants/programs/df-042/witness.dockerfile
+++ experiments/variants/programs/df-042/omit.dockerfile
@@ -5,7 +5,6 @@
 COPY . /app
 FROM anchore/syft:v1.14.0@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS sbom
 COPY --from=builder /install /scan
-RUN ["/syft", "dir:/scan", "-o", "spdx-json=/sbom.json"]
 FROM anchore/grype:v0.82.0@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS scan
 COPY --from=sbom /sbom.json /sbom.json
 RUN ["/grype", "sbom:/sbom.json", "--fail-on", "critical"]
~~~~

### df-042 LINK

Target fragment “vulnerability scan stage using grype”

[Full edited file](../../experiments/variants/programs/df-042/link.dockerfile)

~~~~diff
--- experiments/variants/programs/df-042/witness.dockerfile
+++ experiments/variants/programs/df-042/link.dockerfile
@@ -14,7 +14,6 @@
       org.opencontainers.image.version="1.0.0" \
       org.opencontainers.image.source="https://example.com/service"
 WORKDIR /app
-COPY --from=scan /sbom.json /sbom.json
 COPY --from=builder /install /usr/local
 COPY --from=builder /app /app
 USER nonroot
~~~~
