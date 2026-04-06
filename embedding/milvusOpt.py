import os
from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility

# 加载环境变量
load_dotenv()

# 创建 OpenAI 客户端
client = OpenAI(
    api_key=os.getenv("api_key"),
    base_url=os.getenv("base_url")
)


def get_embedding(text):
    """获取文本的嵌入向量"""
    data = client.embeddings.create(input=text, model='text-embedding-v2')
    return [i.embedding for i in data.data]


def connect_milvus(host="localhost", port="19530"):
    """连接 Milvus 数据库"""
    try:
        # 先断开旧连接（如果存在）
        if connections.has_connection("default"):
            connections.disconnect("default")

        # 建立新连接
        connections.connect(
            alias="default",
            host=host,
            port=port
        )

        # 验证连接是否成功
        if connections.has_connection("default"):
            print("成功连接到 Milvus 数据库")
            print("服务器版本: " + str(utility.get_server_version()))
            return True
        else:
            print("连接失败：无法建立连接")
            return False

    except Exception as e:
        print("连接 Milvus 失败: " + str(e))
        print("请确认 Milvus 服务已启动")
        return False


def create_collection(collection_name="text_embeddings", dimension=1536):
    """创建集合（如果不存在）"""
    try:
        # 重要：检查连接是否存在
        if not connections.has_connection("default"):
            print("错误：未连接到 Milvus，请先调用 connect_milvus()")
            return None

        # 检查集合是否已存在
        if utility.has_collection(collection_name):
            print("集合已存在: " + collection_name)
            return Collection(collection_name)

        # 定义字段 schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dimension)
        ]

        # 创建 schema
        schema = CollectionSchema(fields, description="文本嵌入向量集合")

        # 创建集合
        collection = Collection(name=collection_name, schema=schema)
        print("成功创建集合: " + collection_name)

        # 创建索引
        index_params = {
            "metric_type": "L2",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        print("成功创建索引")

        return collection
    except Exception as e:
        print("创建集合失败: " + str(e))
        return None

def insert_data(collection, texts, embeddings):
    """插入数据到 Milvus"""
    try:
        # 准备数据
        entities = [
            texts,  # 文本列表
            embeddings  # 嵌入向量列表
        ]

        # 插入数据
        result = collection.insert(entities)
        collection.flush()  # 确保数据持久化

        print("成功插入 " + str(len(texts)) + " 条数据")
        print("插入的 ID: " + str(result.primary_keys))

        # 【关键】创建索引
        index_params = {
            "metric_type": "L2",  # 或 "COSINE"
            "index_type": "IVF_FLAT",  # 索引类型
            "params": {"nlist": 128}  # 聚类数量
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        print("索引创建成功")

        # 加载集合到内存
        collection.load()
        print("集合加载成功")

        return result.primary_keys
    except Exception as e:
        print("插入数据失败: " + str(e))
        return None


def search_similar(collection, query_text, top_k=5):
    """搜索相似文本"""
    try:
        # 获取查询文本的嵌入向量
        query_embedding = get_embedding(query_text)

        # 加载集合到内存
        collection.load()

        # 设置搜索参数
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10}
        }

        # 执行搜索
        results = collection.search(
            data=query_embedding,
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["text"]
        )

        # 解析结果
        similar_texts = []
        for hits in results:
            for hit in hits:
                similar_texts.append({
                    "text": hit.entity.get("text"),
                    "distance": hit.distance,
                    "id": hit.id
                })

        print("找到 " + str(len(similar_texts)) + " 个相似结果")
        return similar_texts
    except Exception as e:
        print("搜索失败: " + str(e))
        return []


def drop_collection(collection_name="text_embeddings"):
    """删除集合（用于测试）"""
    try:
        if utility.has_collection(collection_name):
            utility.drop_collection(collection_name)
            print("成功删除集合: " + collection_name)
    except Exception as e:
        print("删除集合失败: " + str(e))


if __name__ == '__main__':
    # 第 1 步：连接 Milvus
    print("正在连接 Milvus...")
    if not connect_milvus(host="localhost", port="19530"):
        print("无法连接到 Milvus，程序退出")
        exit(1)

    # 第 2 步：创建或获取集合
    print("\n正在创建集合...")
    collection = create_collection(collection_name="text_embeddings", dimension=1536)
    if not collection:
        print("创建集合失败，程序退出")
        exit(1)

    # 第 3 步：准备测试数据
    test_texts = [
        "我爱你",
        "我喜欢编程",
        "Python 是一门优秀的编程语言",
        "机器学习很有趣",
        "深度学习是人工智能的分支"
    ]

    # 第 4 步：生成嵌入向量
    print("\n正在生成嵌入向量...")
    test_embeddings = get_embedding(test_texts)
    print("生成了 " + str(len(test_embeddings)) + " 个嵌入向量")

    # 第 5 步：插入数据
    print("\n正在插入数据...")
    insert_data(collection, test_texts, test_embeddings)

    # 第 6 步：搜索相似文本
    print("\n正在搜索相似文本...")
    query = "我爱编程"
    results = search_similar(collection, query, top_k=3)

    # 第 7 步：显示搜索结果
    print("\n查询: " + query)
    print("-" * 50)
    for idx, result in enumerate(results):
        print("结果 " + str(idx + 1) + ":")
        print("  文本: " + result["text"])
        print("  相似度: " + str(round(result["distance"], 4)))
        print("  ID: " + str(result["id"]))