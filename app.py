import gradio as gr
import os
from content_generator import AgenticContentGenerator
import traceback

class AgenticAIApp:
    """Main application class for the Agentic AI Content Generator"""
    
    def __init__(self):
        self.generator = None
        self.api_key = None
    
    def initialize_generator(self, api_key: str):
        """Initialize the content generator with API key"""
        try:
            self.api_key = api_key
            self.generator = AgenticContentGenerator(api_key)
            return "✅ Gemini AI initialized successfully!"
        except Exception as e:
            return f"❌ Error initializing Gemini AI: {str(e)}"
    
    def generate_content(self, topic: str, api_key: str):
        """Generate content for the given topic"""
        if not topic.strip():
            return "Please enter an AI topic to generate content."
        
        if not api_key.strip():
            return "Please enter your Gemini API key first."
        
        try:
            # Initialize generator if not done or API key changed
            if not self.generator or self.api_key != api_key:
                init_result = self.initialize_generator(api_key)
                if "Error" in init_result:
                    return init_result
            
            # Generate structured content
            content_dict = self.generator.generate_structured_content(topic)
            
            # Format for display
            formatted_content = self.generator.format_content_for_display(content_dict)
            
            return formatted_content
            
        except Exception as e:
            error_msg = f"Error generating content: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"
            return error_msg

def create_gradio_interface():
    """Create and configure the Gradio interface"""
    
    app = AgenticAIApp()
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        max-width: 1200px !important;
        margin: auto !important;
    }
    .header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .content-output {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        line-height: 1.6;
        padding: 20px;
        background-color: #f8f9fa;
        border-radius: 10px;
        border: 1px solid #e9ecef;
    }
    """
    
    with gr.Blocks(css=custom_css, title="Agentic AI Content Generator") as interface:
        
        # Header
        gr.HTML("""
        <div class="header">
            <h1>🤖 Agentic AI Content Generator</h1>
            <p>Generate structured AI content using Gemini AI</p>
            <p><strong>Format:</strong> What? | Why? | How? | Real-time Example | Coding Example</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                gr.Markdown("## 🔑 Configuration")
                api_key_input = gr.Textbox(
                    label="Gemini API Key",
                    placeholder="Enter your Gemini API key here...",
                    type="password",
                    info="Get your API key from Google AI Studio"
                )
                
                gr.Markdown("## 📝 Content Generation")
                topic_input = gr.Textbox(
                    label="AI Topic",
                    placeholder="e.g., Machine Learning, Neural Networks, Natural Language Processing...",
                    info="Enter any AI-related topic you want to learn about"
                )
                
                generate_btn = gr.Button(
                    "🚀 Generate Content",
                    variant="primary",
                    size="lg"
                )
                
                # Example topics
                gr.Markdown("### 💡 Example Topics:")
                example_topics = [
                    "Machine Learning",
                    "Deep Learning",
                    "Natural Language Processing",
                    "Computer Vision",
                    "Reinforcement Learning",
                    "Generative AI",
                    "Neural Networks",
                    "Large Language Models"
                ]
                
                for topic in example_topics:
                    gr.Button(
                        topic,
                        size="sm"
                    ).click(
                        fn=lambda t=topic: t,
                        outputs=topic_input
                    )
            
            with gr.Column(scale=2):
                # Output section
                gr.Markdown("## 📄 Generated Content")
                output_display = gr.Markdown(
                    value="Generated content will appear here...",
                    elem_classes=["content-output"]
                )
        
        # Event handlers
        generate_btn.click(
            fn=app.generate_content,
            inputs=[topic_input, api_key_input],
            outputs=output_display
        )
        
        # Enter key support
        topic_input.submit(
            fn=app.generate_content,
            inputs=[topic_input, api_key_input],
            outputs=output_display
        )
        
        # Footer
        gr.HTML("""
        <div style="text-align: center; margin-top: 30px; padding: 20px; color: #666;">
            <p>Built with ❤️ using Gradio and Gemini AI</p>
            <p><strong>Instructions:</strong></p>
            <ol style="text-align: left; display: inline-block;">
                <li>Get your Gemini API key from <a href="https://makersuite.google.com/app/apikey" target="_blank">Google AI Studio</a></li>
                <li>Enter your API key in the configuration section</li>
                <li>Type an AI topic or click on example topics</li>
                <li>Click "Generate Content" to get structured information</li>
            </ol>
        </div>
        """)
    
    return interface

def main():
    """Main function to run the application"""
    print("🚀 Starting Agentic AI Content Generator...")
    print("📝 This app generates structured AI content using Gemini AI")
    print("🔗 Access the app through the provided URL")
    
    # Create and launch the interface
    interface = create_gradio_interface()
    
    # Launch with public sharing disabled by default
    interface.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        show_error=True,
        debug=True
    )

if __name__ == "__main__":
    main()

