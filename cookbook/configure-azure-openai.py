"""
Configure DSPy with Azure OpenAI using managed identity.

Uses DefaultAzureCredential for authentication — no API keys needed.
Works with managed identity in Azure, or az login for local development.

Setup:
    1. Deploy a model in your Azure OpenAI resource
    2. Assign 'Cognitive Services OpenAI User' role to your identity
    3. Install: uv sync --extra azure
    4. Run:    uv run python cookbook/configure-azure-openai.py

Related doc: docs/01-language-models.md
"""

import dspy
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

# Create a token provider using managed identity.
# DefaultAzureCredential tries (in order): environment vars, managed identity,
# Azure CLI, Azure PowerShell, and more.
token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://cognitiveservices.azure.com/.default",
)

# Create the language model client.
# Replace 'your-deployment-name' and 'your-resource' with your actual values.
lm = dspy.LM(
    "azure/your-deployment-name",
    api_base="https://your-resource.openai.azure.com/",
    api_version="2024-12-01-preview",
    azure_ad_token_provider=token_provider,
)

# Set it as the global default.
dspy.configure(lm=lm)

# Verify it works.
qa = dspy.Predict("question -> answer")
result = qa(question="What is the largest planet in our solar system?")

print(f"Answer: {result.answer}")
