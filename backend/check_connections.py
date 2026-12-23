
import os

import boto3
import psycopg
from dotenv import load_dotenv
from botocore.config import Config

load_dotenv()

print("\n===== TIERWISE CONNECTION TEST =====")

# 1. PostgreSQL connection
try:
    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    ) as connection:

        with connection.cursor() as cursor:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()[0]

        print("\n[PASS] PostgreSQL connected")
        print("Database:", os.getenv("POSTGRES_DB"))
        print("Version:", version.split(",")[0])

except Exception as error:
    print("\n[FAIL] PostgreSQL connection failed")
    print(error)


# 2. Silo / S3 connection
try:
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY"),
        region_name=os.getenv("S3_REGION"),
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        ),
    )

    bucket = os.getenv("S3_BUCKET_NAME")

    s3.head_bucket(Bucket=bucket)

    print("\n[PASS] S3-compatible storage connected")
    print("Endpoint:", os.getenv("S3_ENDPOINT_URL"))
    print("Bucket:", bucket)

except Exception as error:
    print("\n[FAIL] S3-compatible storage connection failed")
    print(error)


print("\n===== CONNECTION TEST COMPLETE =====")
