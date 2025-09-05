import gradio as gr
from numpy import full
import requests
import os
import tempfile
import base64
from sklearn import base
import json
 

current_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(current_dir, '..', 'backend', 'src', 'config', 'config.json')

with open(config_path, 'r') as config_file:
    config_data = json.load(config_file)

backend_api_port = str(config_data.get("FASTAPI_PORT", 8000))
ui_port = int(config_data.get("UI_INTERFACE_PORT", 7860))

API_URL = "http://fastapi:" + backend_api_port

def set_model(model_type):
    # set the model type by sending a post request
    payload = {"model_type": model_type}
    try:
        r = requests.post(f"{API_URL}/set_model", json=payload)
        if r.status_code == 200:
            status = "Model -- " + str(model_type) + " -- set successfully!"
            return status
        else:
            return f"Failed to set model: {r.status_code} - {r.text}"
    except Exception as e:
        return f"Error setting model: {str(e)}"

def ingest_pdf(file, url):
    # handle pdf upload or ingestion via url
    if file is not None:
        with open(file, "rb") as f:
            files = {"file": (os.path.basename(file), f, "application/pdf")}
            r = requests.post(f"{API_URL}/ingest/file", files=files)
            return r.json().get("message", "Document processed successfully!")
    elif url:
        r = requests.post(f"{API_URL}/ingest/url", data={"pdf_url": url})
        return r.json().get("message", "Document processed successfully!")
    else:
        return "Please upload a PDF or provide a URL."

def ask_agent_text(query):
    # send text query and optionally get audio reply
    try:
        # send query and get response
        r = requests.post(f"{API_URL}/query", json={"query": query})
        if r.status_code != 200:
            return f"Query failed: {r.status_code}", None
        
        response = r.json().get("response", "")
        
        # try to get audio using tts
        try:
            audio_r = requests.post(f"{API_URL}/tts", json={"text": response})
            if audio_r.status_code == 200:
                # save the audio to a temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                    tmp_file.write(audio_r.content)
                    return response, tmp_file.name
            else:
                return response, None  # return text even if tts fails
        except:
            return response, None  # return text even if tts fails
    
    except Exception as e:
        return f"Error: {str(e)}", None

def ask_agent_voice(audio):
    # send audio query and receive text and audio response
    if audio is None:
        return "No audio file provided.", None
    
    try:
        # read audio content
        with open(audio, "rb") as f:
            audio_content = f.read()
        
        # send audio data to backend
        files = {"audio": ("audio.wav", audio_content, "audio/wav")}
        r = requests.post(f"{API_URL}/voice_query", files=files)
        
        if r.status_code == 200:
            result = r.json()
            response = result.get("response", "")
            
            # if response includes base64 audio
            if "audio_data" in result:
                try:
                    audio_bytes = base64.b64decode(result["audio_data"])
                    # save decoded audio to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                        tmp_file.write(audio_bytes)
                        return response, tmp_file.name
                except Exception as e:
                    print(f"Base64 decode error: {e}")
                    return response, None
            
            # if response includes direct audio bytes
            elif "audio_bytes" in result:
                try:
                    audio_bytes = result["audio_bytes"]
                    # convert string to bytes if needed
                    if isinstance(audio_bytes, str):
                        audio_bytes = audio_bytes.encode('latin-1')
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                        tmp_file.write(audio_bytes)
                        return response, tmp_file.name
                except Exception as e:
                    print(f"Audio bytes error: {e}")
                    return response, None
            
            # if response includes a url to audio
            elif "audio_url" in result:
                try:
                    audio_url = result["audio_url"]
                    # Construct the full URL
                    if audio_url.startswith('/'):
                        full_audio_url = API_URL + audio_url
                    else:
                        full_audio_url = f"{API_URL}/{audio_url}"
                    audio_response = requests.get(full_audio_url)
                    if audio_response.status_code == 200:
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                            tmp_file.write(audio_response.content)
                            return response, tmp_file.name
                except Exception as e:
                    print(f"Failed to fetch audio: HTTP {audio_response.status_code}")
                    return response, None
            
            return response, None
        else:
            return f"Voice query failed with status {r.status_code}: {r.text}", None
            
    except FileNotFoundError:
        return "Audio file not found. Please record audio first.", None
    except Exception as e:
        return f"Error processing audio: {str(e)}", None

# css styles for full page layout
custom_css = """
.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 1rem !important;
}
.header {
    text-align: center;
    padding: 2rem;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 8px;
    margin-bottom: 2rem;
}
.section-title {
    font-size: 1.3rem;
    font-weight: 600;
    margin: 1.5rem 0 1rem 0;
    color: #374151;
}
body {
    margin: 0;
    padding: 0;
}
.response-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1rem;
    font-family: 'Courier New', monospace;
    font-size: 13px;
    line-height: 1.5;
    max-height: 250px !important;
    overflow-y: auto !important;
    white-space: pre-wrap;
}
#text_response textarea{
    max-height: 250px !important;
    overflow-y: auto !important;
    white-space: pre-wrap;
}

"""

with gr.Blocks(css=custom_css, title="Financial Analyst Agent") as demo:
    
    # header section with title and intro
    gr.HTML("""
    <div class="header">
        <h1>📊 Financial Analyst Agent</h1>
        <p>Upload documents and get intelligent financial insights</p>
    </div>
    """)
    # Model Configuration
    gr.HTML('<div class="section-title">⚙️ Model Configuration</div>')
    with gr.Row():
        model_type = gr.Radio(
            # choices=["openai", "gemini", "local"], 
            choices=["openai", "google"],            
            value="google", 
            label="Model Type"
        )
        set_model_btn = gr.Button("Set Model", variant="primary")
    set_model_output = gr.Textbox(label="Status", interactive=False)        
    
    set_model_btn.click(set_model, inputs=model_type, outputs=set_model_output)

    # section to upload pdf or provide url
    gr.HTML('<div class="section-title">📄 Document Upload</div>')
    
    pdf_file = gr.File(
        label="Upload PDF", 
        file_types=[".pdf"],
        height=60
    )
    pdf_url = gr.Textbox(
        label="Or enter PDF URL", 
        placeholder="https://example.com/document.pdf",
        visible=True
    )
    
    ingest_btn = gr.Button("Process Document", variant="primary")
    ingest_output = gr.Textbox(label="Status", interactive=False)
    
    # show url input only if file is not uploaded
    def toggle_pdf_inputs(file):
        if file is not None:
            return gr.update(visible=False)
        else:
            return gr.update(visible=True)
    
    # show file input only if url is not filled
    def toggle_pdf_file(url):
        if url and url.strip():
            return gr.update(visible=False)
        else:
            return gr.update(visible=True)
    
    pdf_file.change(toggle_pdf_inputs, inputs=pdf_file, outputs=pdf_url)
    pdf_url.change(toggle_pdf_file, inputs=pdf_url, outputs=pdf_file)
    
    ingest_btn.click(ingest_pdf, inputs=[pdf_file, pdf_url], outputs=ingest_output)
    
    # section for asking queries
    gr.HTML('<div class="section-title">💬 Ask Questions</div>')
    
    with gr.Tab("Text Query"):
        user_query = gr.Textbox(
            label="Your Question",
            placeholder="What are the key financial metrics?",
            lines=2
        )
        ask_btn = gr.Button("Ask Question", variant="primary")
        
        text_response = gr.Textbox(
            label="Response",
            lines=6,
            interactive=False,
            elem_id="text_response",
        )
        audio_output = gr.Audio(
            label="Audio Response",
            type="filepath"
        )
        ask_btn.click(ask_agent_text, inputs=user_query, outputs=[text_response, audio_output])
    
    with gr.Tab("Voice Query"):    
        mic = gr.Audio(
            type="filepath",
            label="Record Question",
            format="wav",
            show_label=True,
            interactive=True,
            streaming=False,
            show_download_button=True 
        )
        ask_voice_btn = gr.Button("Ask via Voice", variant="primary")
        
        voice_response = gr.Textbox(
            label="Response",
            lines=15,
            interactive=False
        )

        voice_audio_output = gr.Audio(
            label="Audio Response",
            type="filepath"
        )
        
        ask_voice_btn.click(ask_agent_voice, inputs=mic, outputs=[voice_response, voice_audio_output])

# launch the app on local server
if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=ui_port)
