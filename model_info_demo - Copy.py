from huggingface_hub import model_info

model_name = "bert-base-uncased"

info = model_info(model_name)

print("Model ID:", info.id)
print("Pipeline Tag:", info.pipeline_tag)
print("Library:", info.library_name)
print("Tags:", info.tags)
