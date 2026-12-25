provider "aws" {
  region = "us-east-1"
}
resource "aws_s3_bucket" "private" {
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
        StringNotEquals = { "aws:SourceVpce" = "vpce-0fffffffffff" }
      }
    }]
  })
}
