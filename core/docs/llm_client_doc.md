## LlmClient

### Пример использования:
```python
client = LlmClient(model="gpt-3.5-turbo", url="https://api.openai.com/v1/chat/completions", api_key="your-api-key")
response = client("Привет!", system="Ты дружелюбный помощник", client="openai")
print(response)

client = LlmClient(model="local-model", url="http://localhost:1234/v1/completions")
response = client("Привет!", max_tokens=50, client="lmstudio")
print(response)
```
