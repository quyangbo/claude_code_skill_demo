from minio import Minio
from minio.error import S3Error

def main():
    # 1. 实例化MinIo客户端
    client = Minio(" 192.168.10.66:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
        secure=False
    )
    # 2. 上传的文件地址
    source_file = "C:\\users\\qyb\\Desktop\\00_inbox\\检查结果\\GNC\\IMG_20260403_172955.jpg"

    # 3. 桶名
    bucket_name = "python-test-bucket"

    # 4. 对象名字
    destination_file = "my-test-file.jpg"

    # 5. 判断桶是否存在
    found = client.bucket_exists(bucket_name)
    if not found:
        client.make_bucket(bucket_name)
        print("Created bucket", bucket_name)
    else:
        print("Bucket", bucket_name, "already exists")

    # 6. 上传文件
    client.fput_object(
        bucket_name, destination_file, source_file,
    )
    print(
        "上传成功"
    )

if __name__ == "__main__":
    try:
        main()
    except S3Error as exc:
        print("error occurred.", exc)