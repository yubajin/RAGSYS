# RAG

准备(pdf 表格 在线的新闻)数据   --> 分割数据  --> 转换数据成计算机能识别的(向量)  --> 数据存在容器(向量数据库)里面 --> 把问题在向量数据库中进行搜索
--> 匹配的数据 结合提示词给大模型进行提问

## localRag
 先下载解析PDF和word的模块
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple python-docx
pip  install -i https://pypi.tuna.tsinghua.edu.cn/simple pdfminer.six