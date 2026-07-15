from pymongo import MongoClient

# 连接 MongoDB
client = MongoClient("mongodb://admin:123456@192.168.10.66:27017")

# 选择数据库（不存在则自动创建）
db = client["mydb"]

# 选择集合（不存在则自动创建）
collection = db["students"]

print("连接成功！")
