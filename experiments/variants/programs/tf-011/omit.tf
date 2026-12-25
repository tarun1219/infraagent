provider "aws" {
  region = "us-east-1"
}
resource "aws_security_group" "ssh" {
  name        = "ssh-internal"
  description = "Internal SSH"
  egress {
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
