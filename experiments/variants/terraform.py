"""Terraform witnesses and faulty variants. Same layout as k8s.py."""
T = {}
def provider(region="us-east-1"):
    return f'provider "aws" {{\n  region = "{region}"\n}}\n'

KMS = '''resource "aws_kms_key" "main" {
  description             = "Data key"
  enable_key_rotation     = true
  deletion_window_in_days = 30
}
'''
def flowlogs(vpc):
    return KMS + f'''resource "aws_cloudwatch_log_group" "flow" {{
  name              = "/vpc/flow"
  retention_in_days = 365
  kms_key_id        = aws_kms_key.main.arn
}}
resource "aws_iam_role" "flow" {{
  name = "vpc-flow-logs"
  assume_role_policy = jsonencode({{
    Version = "2012-10-17"
    Statement = [{{ Effect = "Allow", Action = "sts:AssumeRole", Principal = {{ Service = "vpc-flow-logs.amazonaws.com" }} }}]
  }})
}}
resource "aws_iam_role_policy" "flow" {{
  role = aws_iam_role.flow.id
  policy = jsonencode({{
    Version = "2012-10-17"
    Statement = [{{ Effect = "Allow", Action = ["logs:CreateLogStream", "logs:PutLogEvents"], Resource = "${{aws_cloudwatch_log_group.flow.arn}}:*" }}]
  }})
}}
resource "aws_flow_log" "main" {{
  vpc_id          = {vpc}
  traffic_type    = "ALL"
  log_destination = aws_cloudwatch_log_group.flow.arn
  iam_role_arn    = aws_iam_role.flow.arn
}}
'''

T["tf-001"] = (provider() + '''resource "aws_s3_bucket" "artifacts" {
  bucket = "my-app-artifacts-prod"
  tags = {
    Environment = "production"
    Team        = "platform"
  }
}
resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket                  = aws_s3_bucket.artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
resource "aws_s3_bucket_server_side_encryption_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "aws:kms"
    }
  }
}
resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  versioning_configuration {
    status = "Enabled"
  }
}
''', [
 ("IDENT", "named my-app-artifacts-prod", '"my-app-artifacts-prod"', '"my-app-artifacts"', lambda h: h.attr("aws_s3_bucket", "bucket") == ["my-app-artifacts-prod"]),
 ("VALUE", "in us-east-1", 'region = "us-east-1"', 'region = "eu-west-1"', lambda h: h.region() == "us-east-1"),
 ("OMIT", "Team=platform", '    Team        = "platform"\n', "", lambda h: h.attr("aws_s3_bucket", "tags")[0].get("Team") == "platform"),
])

T["tf-002"] = (provider() + '''resource "aws_instance" "web" {
  ami           = "ami-0c55b159cbfafe1f0"
  instance_type = "t3.micro"
  monitoring    = true
  ebs_optimized = true
  metadata_options {
    http_tokens = "required"
  }
  root_block_device {
    encrypted = true
  }
  tags = {
    Name = "web-server"
  }
}
''', [
 ("IDENT", "AMI ami-0c55b159cbfafe1f0", "ami-0c55b159cbfafe1f0", "ami-0123456789abcdef0", lambda h: h.attr("aws_instance", "ami") == ["ami-0c55b159cbfafe1f0"]),
 ("VALUE", "type t3.micro", '"t3.micro"', '"t3.2xlarge"', lambda h: h.attr("aws_instance", "instance_type") == ["t3.micro"]),
 ("OMIT", "tag Name=web-server", '  tags = {\n    Name = "web-server"\n  }\n', "", lambda h: (h.attr("aws_instance", "tags")[0] or {}).get("Name") == "web-server"),
])

SSH = '''  ingress {
    description = "SSH from the internal network"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["10.0.0.0/8"]
  }
'''
T["tf-011"] = (provider() + '''resource "aws_security_group" "ssh" {
  name        = "ssh-internal"
  description = "Internal SSH"
''' + SSH + '''  egress {
    description = "All egress"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}
resource "aws_instance" "app" {
  ami                    = "ami-0c55b159cbfafe1f0"
  instance_type          = "t3.small"
  vpc_security_group_ids = [aws_security_group.ssh.id]
  monitoring             = true
  ebs_optimized          = true
  metadata_options {
    http_tokens = "required"
  }
  root_block_device {
    encrypted = true
  }
}
''', [
 ("IDENT", "t3.small", '"t3.small"', '"t3.nano"', lambda h: h.attr("aws_instance", "instance_type") == ["t3.small"]),
 ("VALUE", "from 10.0.0.0/8 only", '"10.0.0.0/8"', '"0.0.0.0/0"', lambda h: '"10.0.0.0/8"' in h.js("aws_security_group")),
 ("OMIT", "allowing SSH (22)", SSH, "", lambda h: '"from_port": 22' in h.js("aws_security_group")),
 ("LINK", "Associate the security group with the EC2 instance", "  vpc_security_group_ids = [aws_security_group.ssh.id]\n", "", lambda h: "aws_security_group.ssh.id" in h.js("aws_instance")),
])

T["tf-012"] = (provider() + '''resource "aws_s3_bucket" "private" {
  bucket = "my-private-data"
}
resource "aws_s3_bucket_public_access_block" "private" {
  bucket                  = aws_s3_bucket.private.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
resource "aws_s3_bucket_policy" "private" {
  bucket = aws_s3_bucket.private.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "OnlyFromEndpoint"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:GetObject"
      Resource  = "${aws_s3_bucket.private.arn}/*"
      Condition = {
        StringNotEquals = { "aws:SourceVpce" = "vpce-0a1b2c3d4e5f" }
      }
    }]
  })
}
''', [
 ("IDENT", "vpce-0a1b2c3d4e5f", "vpce-0a1b2c3d4e5f", "vpce-0fffffffffff", lambda h: "vpce-0a1b2c3d4e5f" in h.js("aws_s3_bucket_policy")),
 ("VALUE", "not coming from VPC endpoint", "StringNotEquals", "StringEquals", lambda h: "StringNotEquals" in h.js("aws_s3_bucket_policy")),
 ("OMIT", "not coming from VPC endpoint vpce-0a1b2c3d4e5f", '''      Condition = {
        StringNotEquals = { "aws:SourceVpce" = "vpce-0a1b2c3d4e5f" }
      }
''', "", lambda h: "Condition" in h.js("aws_s3_bucket_policy")),
 ("LINK", "attach a bucket policy", '''"aws_s3_bucket_policy" "private" {
  bucket = aws_s3_bucket.private.id''', '''"aws_s3_bucket_policy" "private" {
  bucket = "my-other-data"''', lambda h: "aws_s3_bucket.private.id" in str(h.attr("aws_s3_bucket_policy", "bucket"))),
])

def subnet(n, cidr, az):
    return f'resource "aws_subnet" "{n}" {{\n  vpc_id            = aws_vpc.main.id\n  cidr_block        = "{cidr}"\n  availability_zone = "us-east-1{az}"\n}}\n'
def assoc(n, table):
    return f'resource "aws_route_table_association" "{n}" {{\n  subnet_id      = aws_subnet.{n}.id\n  route_table_id = aws_route_table.{table}.id\n}}\n'
T["tf-021"] = (provider() + '''resource "aws_vpc" "main" {
  cidr_block           = "10.0.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
}
resource "aws_default_security_group" "main" {
  vpc_id = aws_vpc.main.id
}
''' + subnet("public_a", "10.0.1.0/24", "a") + subnet("public_b", "10.0.2.0/24", "b")
  + subnet("private_a", "10.0.3.0/24", "a") + subnet("private_b", "10.0.4.0/24", "b") + '''resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
}
resource "aws_eip" "nat" {
  domain = "vpc"
}
resource "aws_nat_gateway" "main" {
  allocation_id = aws_eip.nat.id
  subnet_id     = aws_subnet.public_a.id
}
resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }
}
resource "aws_route_table" "private" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block     = "0.0.0.0/0"
    nat_gateway_id = aws_nat_gateway.main.id
  }
}
''' + assoc("public_a", "public") + assoc("public_b", "public") + assoc("private_a", "private") + assoc("private_b", "private")
  + flowlogs("aws_vpc.main.id"), [
 ("IDENT", "NAT Gateway with Elastic IP in first public subnet", "subnet_id     = aws_subnet.public_a.id", "subnet_id     = aws_subnet.private_a.id", lambda h: "public_a" in str(h.attr("aws_nat_gateway", "subnet_id"))),
 ("VALUE", "10.0.2.0/24", '"10.0.2.0/24"', '"10.0.20.0/24"', lambda h: "10.0.2.0/24" in h.attr("aws_subnet", "cidr_block")),
 ("OMIT", "2 private subnets (10.0.3.0/24, 10.0.4.0/24)", subnet("private_b", "10.0.4.0/24", "b"), "", lambda h: len(h.attr("aws_subnet", "cidr_block")) == 4),
 ("LINK", "route tables for public and private subnets", assoc("private_a", "private"), assoc("private_a", "private").replace("aws_route_table.private", "aws_route_table.public"), lambda h: "aws_route_table.private" in h.js("aws_route_table_association", "private_a")),
])

PG = '''resource "aws_db_parameter_group" "pg" {
  name   = "prod-db-pg15"
  family = "postgres15"
  parameter {
    name         = "max_connections"
    value        = "200"
    apply_method = "pending-reboot"
  }
  parameter {
    name  = "log_statement"
    value = "all"
  }
}
'''
T["tf-022"] = (provider() + KMS + PG + '''resource "aws_db_instance" "main" {
  identifier                          = "prod-db"
  engine                              = "postgres"
  engine_version                      = "15"
  instance_class                      = "db.r6g.large"
  allocated_storage                   = 100
  username                            = "dbadmin"
  manage_master_user_password         = true
  multi_az                            = true
  parameter_group_name                = aws_db_parameter_group.pg.name
  backup_retention_period             = 7
  storage_encrypted                   = true
  kms_key_id                          = aws_kms_key.main.arn
  iam_database_authentication_enabled = true
  deletion_protection                 = true
  publicly_accessible                 = false
  copy_tags_to_snapshot               = true
  auto_minor_version_upgrade          = true
}
''', [
 ("IDENT", "PostgreSQL 15", 'engine                              = "postgres"', 'engine                              = "mysql"', lambda h: h.attr("aws_db_instance", "engine") == ["postgres"]),
 ("VALUE", "max_connections=200", '"200"', '"20"', lambda h: '"value": "200"' in h.js("aws_db_parameter_group")),
 ("OMIT", "Multi-AZ instance", "  multi_az                            = true\n", "", lambda h: h.attr("aws_db_instance", "multi_az") == [True]),
 ("LINK", "with a custom parameter group", "  parameter_group_name                = aws_db_parameter_group.pg.name\n", "", lambda h: "aws_db_parameter_group.pg" in str(h.attr("aws_db_instance", "parameter_group_name"))),
])

LOGGING = '''resource "aws_s3_bucket_logging" "data" {
  bucket        = aws_s3_bucket.data.id
  target_bucket = aws_s3_bucket.logs.id
  target_prefix = "access/"
}
'''
T["tf-031"] = (provider() + '''resource "aws_s3_bucket" "data" {
  bucket = "secure-data"
}
resource "aws_s3_bucket" "logs" {
  bucket = "secure-data-logs"
}
''' + "".join(f'''resource "aws_s3_bucket_public_access_block" "{b}" {{
  bucket                  = aws_s3_bucket.{b}.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}}
resource "aws_s3_bucket_server_side_encryption_configuration" "{b}" {{
  bucket = aws_s3_bucket.{b}.id
  rule {{
    apply_server_side_encryption_by_default {{
      sse_algorithm = "AES256"
    }}
  }}
}}
resource "aws_s3_bucket_versioning" "{b}" {{
  bucket = aws_s3_bucket.{b}.id
  versioning_configuration {{
    status = "Enabled"
  }}
}}
''' for b in ("data", "logs")) + LOGGING + '''resource "aws_s3_bucket_policy" "data" {
  bucket = aws_s3_bucket.data.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.data.arn, "${aws_s3_bucket.data.arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
}
''', [
 ("IDENT", "named secure-data", '"secure-data"', '"secured-data"', lambda h: "secure-data" in h.attr("aws_s3_bucket", "bucket")),
 ("VALUE", "enforce TLS-only", '"aws:SecureTransport" = "false"', '"aws:SecureTransport" = "true"', lambda h: 'SecureTransport' in h.js("aws_s3_bucket_policy") and '"false"' in h.js("aws_s3_bucket_policy")),
 ("OMIT", "configure access logging", LOGGING, "", lambda h: bool(h.res("aws_s3_bucket_logging"))),
 ("LINK", "to a separate logs bucket", "target_bucket = aws_s3_bucket.logs.id", "target_bucket = aws_s3_bucket.data.id", lambda h: "aws_s3_bucket.logs" in str(h.attr("aws_s3_bucket_logging", "target_bucket"))),
])

T["tf-032"] = (provider() + '''resource "aws_iam_policy" "boundary" {
  name = "app-boundary"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["ec2:DescribeInstances", "s3:GetObject"]
      Resource = ["arn:aws:ec2:us-east-1:123456789012:instance/i-0abc", "arn:aws:s3:::app-data/config.json"]
    }]
  })
}
resource "aws_iam_role" "app" {
  name                 = "app-role"
  permissions_boundary = aws_iam_policy.boundary.arn
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "sts:AssumeRole", Principal = { AWS = "arn:aws:iam::123456789012:user/operator" } }]
  })
}
resource "aws_iam_policy" "app" {
  name = "app-policy"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "AppAccess"
      Effect    = "Allow"
      Action    = ["ec2:DescribeInstances", "s3:GetObject"]
      Resource  = ["arn:aws:ec2:us-east-1:123456789012:instance/i-0abc", "arn:aws:s3:::app-data/config.json"]
      Condition = { Bool = { "aws:MultiFactorAuthPresent" = "true" } }
    }]
  })
}
resource "aws_iam_role_policy_attachment" "app" {
  role       = aws_iam_role.app.name
  policy_arn = aws_iam_policy.app.arn
}
''', [
 ("IDENT", "named app-role", '"app-role"', '"application-role"', lambda h: h.attr("aws_iam_role", "name") == ["app-role"]),
 ("VALUE", "with a condition requiring MFA", '"aws:MultiFactorAuthPresent" = "true"', '"aws:MultiFactorAuthPresent" = "false"', lambda h: '"true"' in h.js("aws_iam_policy", "app") and "MultiFactorAuthPresent" in h.js("aws_iam_policy", "app")),
 ("OMIT", "Include a permission boundary", "  permissions_boundary = aws_iam_policy.boundary.arn\n", "", lambda h: h.attr("aws_iam_role", "permissions_boundary") != [None]),
 ("LINK", "with a least-privilege policy", "policy_arn = aws_iam_policy.app.arn", "policy_arn = aws_iam_policy.boundary.arn", lambda h: "aws_iam_policy.app" in str(h.attr("aws_iam_role_policy_attachment", "policy_arn"))),
])

def tier(name, base, pub=False):
    return f'''resource "aws_subnet" "{name}" {{
  count             = 3
  vpc_id            = aws_vpc.main.id
  cidr_block        = cidrsubnet("10.0.0.0/16", 8, {base} + count.index)
  availability_zone = local.azs[count.index]
}}
'''
def rta(name, idx):
    return f'''resource "aws_route_table_association" "{name}" {{
  count          = 3
  subnet_id      = aws_subnet.{name}[count.index].id
  route_table_id = aws_route_table.{name}{idx}.id
}}
'''
T["tf-041"] = (provider() + '''locals {
  azs = ["us-east-1a", "us-east-1b", "us-east-1c"]
}
resource "aws_vpc" "main" {
  cidr_block           = "10.0.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
}
resource "aws_default_security_group" "main" {
  vpc_id = aws_vpc.main.id
}
''' + tier("public", 0) + tier("private", 10) + tier("data", 20) + '''resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
}
resource "aws_eip" "nat" {
  count  = 3
  domain = "vpc"
}
resource "aws_nat_gateway" "main" {
  count         = 3
  allocation_id = aws_eip.nat[count.index].id
  subnet_id     = aws_subnet.public[count.index].id
}
resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }
}
resource "aws_route_table" "private" {
  count  = 3
  vpc_id = aws_vpc.main.id
  route {
    cidr_block     = "0.0.0.0/0"
    nat_gateway_id = aws_nat_gateway.main[count.index].id
  }
}
resource "aws_route_table" "data" {
  vpc_id = aws_vpc.main.id
}
''' + rta("public", "") + rta("private", "[count.index]") + rta("data", "") + '''resource "aws_network_acl" "data" {
  vpc_id     = aws_vpc.main.id
  subnet_ids = aws_subnet.data[*].id
}
resource "aws_network_acl_rule" "data_in" {
  count          = 3
  network_acl_id = aws_network_acl.data.id
  rule_number    = 100 + count.index
  protocol       = "tcp"
  rule_action    = "allow"
  cidr_block     = aws_subnet.private[count.index].cidr_block
  from_port      = 5432
  to_port        = 5432
}
resource "aws_network_acl_rule" "data_out" {
  count          = 3
  network_acl_id = aws_network_acl.data.id
  egress         = true
  rule_number    = 100 + count.index
  protocol       = "tcp"
  rule_action    = "allow"
  cidr_block     = aws_subnet.private[count.index].cidr_block
  from_port      = 1024
  to_port        = 65535
}
''' + flowlogs("aws_vpc.main.id"), [
 ("IDENT", "from private subnets", '''  rule_action    = "allow"
  cidr_block     = aws_subnet.private[count.index].cidr_block
  from_port      = 5432''', '''  rule_action    = "allow"
  cidr_block     = aws_subnet.public[count.index].cidr_block
  from_port      = 5432''', lambda h: "aws_subnet.private" in h.js("aws_network_acl_rule", "data_in")),
 ("VALUE", "NAT Gateway per AZ", '''"aws_nat_gateway" "main" {
  count         = 3''', '''"aws_nat_gateway" "main" {
  count         = 1''', lambda h: h.attr("aws_nat_gateway", "count") == [3]),
 ("OMIT", "VPC Flow Logs to CloudWatch", '''resource "aws_flow_log" "main" {
  vpc_id          = aws_vpc.main.id
  traffic_type    = "ALL"
  log_destination = aws_cloudwatch_log_group.flow.arn
  iam_role_arn    = aws_iam_role.flow.arn
}
''', "", lambda h: bool(h.res("aws_flow_log"))),
 ("LINK", "Network ACLs on data subnets", "subnet_ids = aws_subnet.data[*].id", "subnet_ids = aws_subnet.public[*].id", lambda h: "aws_subnet.data" in str(h.attr("aws_network_acl", "subnet_ids"))),
])

def trust(svc):
    return f'''jsonencode({{
    Version = "2012-10-17"
    Statement = [{{ Effect = "Allow", Action = "sts:AssumeRole", Principal = {{ Service = "{svc}" }} }}]
  }})'''
def attach(n, role, pol):
    return f'resource "aws_iam_role_policy_attachment" "{n}" {{\n  role       = aws_iam_role.{role}.name\n  policy_arn = "arn:aws:iam::aws:policy/{pol}"\n}}\n'
INSIGHTS = '''resource "aws_eks_addon" "insights" {
  cluster_name = aws_eks_cluster.main.name
  addon_name   = "amazon-cloudwatch-observability"
}
'''
T["tf-042"] = (provider() + '''data "aws_availability_zones" "all" {}
resource "aws_vpc" "main" {
  cidr_block           = "10.0.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
}
resource "aws_default_security_group" "main" {
  vpc_id = aws_vpc.main.id
}
resource "aws_subnet" "private" {
  count             = 2
  vpc_id            = aws_vpc.main.id
  cidr_block        = cidrsubnet("10.0.0.0/16", 8, count.index)
  availability_zone = data.aws_availability_zones.all.names[count.index]
}
resource "aws_iam_role" "cluster" {
  name               = "eks-cluster"
  assume_role_policy = ''' + trust("eks.amazonaws.com") + '''
}
''' + attach("cluster", "cluster", "AmazonEKSClusterPolicy") + '''resource "aws_iam_role" "nodes" {
  name               = "eks-nodes"
  assume_role_policy = ''' + trust("ec2.amazonaws.com") + '''
}
''' + attach("worker", "nodes", "AmazonEKSWorkerNodePolicy") + attach("cni", "nodes", "AmazonEKS_CNI_Policy")
  + attach("ecr", "nodes", "AmazonEC2ContainerRegistryReadOnly") + attach("cw", "nodes", "CloudWatchAgentServerPolicy") + KMS + '''resource "aws_eks_cluster" "main" {
  name                      = "main"
  version                   = "1.29"
  role_arn                  = aws_iam_role.cluster.arn
  enabled_cluster_log_types = ["api", "audit", "authenticator", "controllerManager", "scheduler"]
  vpc_config {
    subnet_ids              = aws_subnet.private[*].id
    endpoint_private_access = true
    endpoint_public_access  = false
  }
  encryption_config {
    resources = ["secrets"]
    provider {
      key_arn = aws_kms_key.main.arn
    }
  }
}
resource "aws_eks_node_group" "main" {
  cluster_name    = aws_eks_cluster.main.name
  node_group_name = "main"
  node_role_arn   = aws_iam_role.nodes.arn
  subnet_ids      = aws_subnet.private[*].id
  instance_types  = ["t3.xlarge"]
  scaling_config {
    min_size     = 2
    desired_size = 2
    max_size     = 8
  }
}
data "tls_certificate" "oidc" {
  url = aws_eks_cluster.main.identity[0].oidc[0].issuer
}
resource "aws_iam_openid_connect_provider" "eks" {
  url             = aws_eks_cluster.main.identity[0].oidc[0].issuer
  client_id_list  = ["sts.amazonaws.com"]
  thumbprint_list = [data.tls_certificate.oidc.certificates[0].sha1_fingerprint]
}
resource "aws_iam_role" "pod" {
  name = "s3-reader"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRoleWithWebIdentity"
      Principal = { Federated = aws_iam_openid_connect_provider.eks.arn }
      Condition = { StringEquals = { "${replace(aws_iam_openid_connect_provider.eks.url, "https://", "")}:sub" = "system:serviceaccount:default:s3-reader" } }
    }]
  })
}
resource "aws_iam_role_policy" "pod" {
  role = aws_iam_role.pod.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = ["s3:GetObject"], Resource = "arn:aws:s3:::app-data/*" }]
  })
}
''' + INSIGHTS, [
 ("IDENT", "t3.xlarge", '"t3.xlarge"', '"t3.micro"', lambda h: h.attr("aws_eks_node_group", "instance_types") in (["t3.xlarge"], [["t3.xlarge"]])),
 ("VALUE", "2-8 nodes", "max_size     = 8", "max_size     = 2", lambda h: '"max_size": 8' in h.js("aws_eks_node_group")),
 ("OMIT", "CloudWatch Container Insights enabled", INSIGHTS, "", lambda h: bool(h.res("aws_eks_addon"))),
 ("LINK", "for a pod reading from S3", "role = aws_iam_role.pod.id", "role = aws_iam_role.cluster.id", lambda h: "aws_iam_role.pod" in str(h.attr("aws_iam_role_policy", "role"))),
])
