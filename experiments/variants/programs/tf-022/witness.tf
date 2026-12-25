provider "aws" {
  region = "us-east-1"
}
resource "aws_kms_key" "main" {
  description             = "Data key"
  enable_key_rotation     = true
  deletion_window_in_days = 30
}
resource "aws_db_parameter_group" "pg" {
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
resource "aws_db_instance" "main" {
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
