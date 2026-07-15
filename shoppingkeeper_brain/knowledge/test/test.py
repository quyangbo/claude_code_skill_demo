import urllib.request
import urllib.error
import json


def test_dashscope_api_key(api_key: str) -> bool:
    """
    测试阿里云百炼 (DashScope) 的 API Key 是否有效。
    原理：尝试请求 DashScope 的模型列表接口。
    """
    # DashScope 获取文本生成模型列表的公共 Endpoint
    url = "https://dashscope.aliyuncs.com/api/v1/models"

    # 构造请求头，带上你的 API Key
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    # 构造请求对象
    req = urllib.request.Request(url, headers=headers, method="GET")

    try:
        print(f"正在测试 API Key: {api_key[:5]}...{api_key[-4:]}")
        # 发送请求并等待响应，设置超时时间防止卡死
        with urllib.request.urlopen(req, timeout=10) as response:
            # 如果能顺利走到这里，说明 HTTP 状态码是 2xx
            if response.status == 200:
                print("✅ 成功: API Key 测试通过，权限有效！")

                # 还可以打印一点返回的数据确认一下
                body = response.read().decode("utf-8")
                data = json.loads(body)
                print(f"   (成功获取到 {len(data.get('data', []))} 个可用模型信息)")
                return True
            else:
                print(f"⚠️ 警告: 请求成功，但状态码异常: {response.status}")
                return False

    except urllib.error.HTTPError as e:
        # HTTPError 会捕获 4xx 和 5xx 的错误
        if e.code == 401:
            print(
                "❌ 失败 (401 Unauthorized): API Key 无效或未授权。请检查 Key 是否复制完整。"
            )
        elif e.code == 403:
            print(
                "❌ 失败 (403 Forbidden): API Key 没有权限访问该接口。可能是账户欠费或未开通服务。"
            )
        else:
            print(
                f"❌ 失败 ({e.code}): 服务器返回错误。详情: {e.read().decode('utf-8')}"
            )
        return False

    except urllib.error.URLError as e:
        # 捕获网络连接层面的错误（如断网、DNS解析失败）
        print(f"❌ 网络错误: 无法连接到服务器。详情: {e.reason}")
        return False

    except Exception as e:
        print(f"❌ 发生未知错误: {e}")
        return False


# ==========================================
# 使用示例：
# ==========================================
if __name__ == "__main__":
    # 替换成你真实的 API Key
    YOUR_BAILIAN_API_KEY = "sk-ws-H.EMIIIYM.RaZ6.MEUCIQC-EaZVZMpGGj0B9gJp73dooCK8pdVCmL7MjcpCmXU7wgIgSGWuX3Mh13URDUCzWmf91SN9BOSiUxOScD0KvkIgIhg"

    test_dashscope_api_key(YOUR_BAILIAN_API_KEY)
