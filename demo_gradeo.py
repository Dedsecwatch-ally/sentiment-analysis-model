# demo_gradio.py
import gradio as gr
from inference import predict

def classify(text):
    out = predict([text])[0]
    return f"{out['prediction']} ({out['score']:.3f})"

iface = gr.Interface(fn=classify, inputs="text", outputs="text", title="Sentiment Classifier")
iface.launch()