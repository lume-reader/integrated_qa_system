环境是conda env rag_env
不要编写额外的任何冗余代码
不要自行执行任何代码
关键步骤需要写注释
尽量不使用硬编码

## 代码结构约定

- 优化文件时同步整理类内方法顺序：初始化 → 对外入口 → 主流程 → 主流程调用到的辅助方法，用分节注释隔开；只调顺序和加注释，不改逻辑。

## 数据约定

- 向量库主键统一用 `document_process` 写入的 `metadata["id"]`，格式 `{file_key}_{part_id}_p{j}_child_{k}`。
- 禁止再用 `md5(page_content)` 之类自行生成主键（课程原版 `vector_store.add_documents` 里的 `text_hash` 就是要替换的写法）。
- `file_key` 由 `_file_key(source, relative_path)` 计算，不依赖绝对路径、遍历下标或加载顺序。