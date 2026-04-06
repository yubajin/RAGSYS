
import os
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from dotenv import load_dotenv
from openai import OpenAI
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer

# 按照固定字符切割文档
def sliding_window_chunks(text, chunk_size, stride):
    # chunk_size: 每个片段的长度 (250字符)
    # stride: 每次滑动的步长 (100字符)
    # 作用：让相邻片段有重叠，避免关键信息被切断
    return [text[i:i + chunk_size] for i in range(0, len(text), stride)]


# 读取PDF  分割文档
def extract_text_from_pdf(filename, page_numbers=None, min_line_length=1):
    '''从 PDF 文件中（按指定页码）提取文字'''
    paragraphs = []
    buffer = ''
    full_text = ''
    # 提取全部文本
    for i, page_layout in enumerate(extract_pages(filename)):
        # print(i, page_layout)
        # 如果指定了页码范围，跳过范围外的页
        if page_numbers is not None and i not in page_numbers:
            continue
        for element in page_layout:
            # print(element)
            # 检查element是不是文本
            if isinstance(element, LTTextContainer):
                # print(element)
                # print(element.get_text())
                # 将换行和空格去掉
                full_text += element.get_text().replace("\n", "").replace(" ", "")
                # print(full_text)
    # print(full_text)
    if full_text:
        # 调用切割函数
        text_chunks = sliding_window_chunks(full_text, 250, 100)
        for text in text_chunks:
            paragraphs.append(text)
    return paragraphs

class MyVectorDBConnector:
    def __init__(self, collection_name="ragdemo", dimension=1536):
        """
        初始化 Milvus 连接和集合
        :param collection_name: 集合名称
        :param dimension: 向量维度，需与 embedding 模型输出一致 (通义千问 v2 通常为 1536)
        """
        self.collection_name = collection_name
        self.dimension = dimension

        # 1. 连接 Milvus (默认本地地址)
        # 如果使用 Milvus Lite: from milvus_lite import MilvusLite; self.db = MilvusLite("rag_demo.db")
        connections.connect(host="localhost", port="19530")

        # 2. 创建或获取集合
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """创建集合 Schema 并建立索引"""
        if utility.has_collection(self.collection_name):
            print("集合已存在，直接加载: " + self.collection_name)
            return Collection(self.collection_name)

        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="document", dtype=DataType.VARCHAR, max_length=65535),  # 存储原文
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimension)
        ]

        # 创建 Schema
        schema = CollectionSchema(fields, description="RAG Demo Collection")
        collection = Collection(self.collection_name, schema)

        # 创建索引 (IVF_FLAT 适合中小规模数据)
        index_params = {
            "metric_type": "L2",  # 或者 "L2"
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        print("集合与索引创建成功: " + self.collection_name)

        return collection

    def get_embeddings(self, texts, model="text-embedding-v2"):
        '''封装 qwen 的 Embedding 模型接口'''
        # 注意：client 需要在外部定义或传入
        data = client.embeddings.create(input=texts, model=model).data
        return [x.embedding for x in data]

    def add_documents(self, instructions):
        '''向 collection 中添加文档与向量'''
        if not instructions:
            return

        # 1. 将数据向量化
        embeddings = self.get_embeddings(instructions)

        # 2. 准备插入的数据 (顺序必须与 Schema 定义一致: document, embedding)
        # id 是 auto_id，所以不需要手动传入
        entities = [
            instructions,  # document 字段
            embeddings  # embedding 字段
        ]

        # 3. 插入数据
        self.collection.insert(entities)
        self.collection.flush()  # 确保持久化
        print("成功插入 " + str(len(instructions)) + " 条文档")

    def search(self, query, n_results):
        '''检索向量数据库'''
        # 1. 加载集合到内存 (搜索前必须执行)
        self.collection.load()

        # 2. 查询向量化
        query_embedding = self.get_embeddings([query])

        # 3. 设置搜索参数
        search_params = {
            "metric_type": "L2",  # 必须与创建索引时一致
            "params": {"nprobe": 10}
        }

        # 4. 执行搜索
        results = self.collection.search(
            data=query_embedding,
            anns_field="embedding",
            param=search_params,
            limit=n_results,
            output_fields=["document"]  # 返回原文
        )

        # 5. 格式化返回结果，使其结构与原 Chroma 版本兼容
        # Chroma 返回格式: {'documents': [[doc1, doc2]], 'distances': [[d1, d2]]}
        formatted_results = {
            "documents": [],
            "distances": []
        }

        for hits in results:
            docs = []
            dists = []
            for hit in hits:
                docs.append(hit.entity.get("document"))
                dists.append(hit.distance)
            formatted_results["documents"].append(docs)
            formatted_results["distances"].append(dists)

        return formatted_results

class RAG_bot():
    def __init__(self, vector_db, n_res):
        self.vector_db = vector_db
        self.n_res = n_res
    # llm模型
    def get_completion(self, prompt, model="qwen-turbo"):
        '''封装 千问 接口'''
        messages = [{"role": "user", "content": prompt}]
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,  # 模型输出的随机性，0 表示随机性最小
        )
        return response.choices[0].message.content


    def chat(self, queyr):
        # 1.检索
        search_Data = self.vector_db.search(queyr, self.n_res)
        print(search_Data['documents'][0])
        # 2. 构建提示词
        prompt = prompt_template.replace('__INFO__', '\n'.join(search_Data['documents'][0])).replace('__QUERY__', queyr)
        response = self.get_completion(prompt)
        print('AI回复的内容：', response)



if __name__ == '__main__':
    load_dotenv()
    client = OpenAI(api_key=os.getenv("api_key"),
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    prompt_template = """
        你是一个问答机器人。
        你的任务是根据下述给定的已知信息回答用户问题。
        确保你的回复完全依据下述已知信息。不要编造答案。
        如果下述已知信息不足以回答用户的问题，请直接回复"我无法回答您的问题"。

        已知信息:
        __INFO__

        用户问：
        __QUERY__

        请用中文回答用户问题。
        """
    page_data = extract_text_from_pdf('财务管理文档.pdf', page_numbers=[0, 1, 2])
    # print(page_data)
    # 创建向量数据库对象
    vector_db = MyVectorDBConnector()
    # 添加向量
    vector_db.add_documents(page_data)

    # 创建机器人对象
    rag_bot = RAG_bot(vector_db, n_res=2)
    rag_bot.chat('财务管理权限划分')



