provider "aws" {
  region = "us-east-1"
}
resource "aws_iam_policy" "boundary" {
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
  name                 = "application-role"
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
