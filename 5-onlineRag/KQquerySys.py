

import os
from http import HTTPStatus
from dashscope import Application
from dotenv import load_dotenv
load_dotenv()

response = Application.call(
    # 若没有配置环境变量，可用百炼API Key将下行替换为：api_key="sk-xxx"。但不建议在生产环境中直接将API Key硬编码到代码中，以减少API Key泄露风险。
    api_key=os.getenv("api_key"),
    app_id='e99fe6646fdb4a8d8057375a09238552',# 替换为实际的应用 ID
    prompt='公司的离职规定')

if response.status_code != HTTPStatus.OK:
    print('request_id={}'.format(response.request_id))
    print('code={}'.format(response.status_code))
    print('message={}'.format(response.message))
    print('请参考文档：https://help.aliyun.com/zh/model-studio/developer-reference/error-code')

else:
    print(response.output.text)
