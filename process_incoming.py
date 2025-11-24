import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import requests
import joblib


def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    embedding = r.json()["embeddings"] 
    return embedding
  
def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        # "model": "deepseek-r1",  // Not using this because slow and inefficient response
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })

    response = r.json()
    return response

df=joblib.load('dataframe.joblib')
incoming_query=input("Ask a question: ")
question_embedding=create_embedding([incoming_query])[0]

similarity=cosine_similarity(np.vstack(df['embedding'].values),[question_embedding]).flatten()
top_results=5
max_similarity=similarity.argsort()[::-1][0:top_results]
new_df=df.iloc[max_similarity]

# for index,item in new_df.iterrows():
#   print(index,item["title"],item["number"],item["text"],item["start"],item["end"])

prompt=f"""
I am teaching Python programming in my Python Tutorial Course. 
Here are video subtitle chunks containing: 
- video title 
- video number 
- start time in seconds 
- end time in seconds 
- the text spoken at that time

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}

---------------------------------
"{incoming_query}"

The user asked this question related to the video content. You must answer in a natural, human way 
(don't mention the above format — it is only for you).

Your job:
- Identify where the requested topic is taught in the videos  
- Mention the specific video number/title  
- Mention the exact timestamp or range (start → end) where that topic appears  
- Briefly explain what is covered there  
- Guide the user to go to that specific video and timestamp  

If the user asks anything unrelated to Python or not covered in the course, politely tell them 
that you can only answer questions related to the Python Tutorial Course.
"""

response=inference(prompt)["response"]
print(response)

with open('response.txt','w') as f:
    f.write(response) 