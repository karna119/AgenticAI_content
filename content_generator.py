import google.generativeai as genai
import os
from typing import Dict, Any
import json

class AgenticContentGenerator:
    """
    An agentic AI that generates structured content for AI topics using Gemini AI.
    Follows the format: What? Why? How? Real-time Example, Coding Example
    """
    
    def __init__(self, api_key: str = None):
        """Initialize the content generator with Gemini AI"""
        if api_key:
            genai.configure(api_key=api_key)
        else:
            # Try to get API key from environment
            api_key = os.getenv('GEMINI_API_KEY')
            if not api_key:
                raise ValueError("Gemini API key is required. Set GEMINI_API_KEY environment variable or pass it directly.")
            genai.configure(api_key=api_key)
        
        # Initialize the model
        self.model = genai.GenerativeModel('gemini-2.5-flash')
    def generate_structured_content(self, topic: str) -> Dict[str, str]:
        """
        Generate structured content for a given AI topic
        
        Args:
            topic (str): The AI topic to generate content for
            
        Returns:
            Dict[str, str]: Structured content with keys: what, why, how, realtime_example, coding_example
        """
        
        prompt = f"""
        You are an expert AI educator. Generate comprehensive, educational content about the AI topic: "{topic}"

        Structure your response in exactly this JSON format:
        {{
            "what": "Clear definition and explanation of what {topic} is",
            "why": "Detailed explanation of why {topic} is important, its benefits, and significance in AI",
            "how": "Step-by-step explanation of how {topic} works, including key concepts and processes",
            "realtime_example": "A concrete, real-world example of {topic} being used in practice today",
            "coding_example": "A practical Python code example demonstrating {topic} with comments explaining each part"
        }}

        Requirements:
        - Each section should be comprehensive (200-400 words)
        - Use clear, educational language
        - Make the coding example functional and well-commented
        - Ensure the real-time example is current and specific
        - Focus on practical understanding
        
        Topic: {topic}
        """
        
        try:
            response = self.model.generate_content(prompt)
            content_text = response.text
            
            # Try to parse JSON response
            try:
                # Clean the response text to extract JSON
                start_idx = content_text.find('{')
                end_idx = content_text.rfind('}') + 1
                json_str = content_text[start_idx:end_idx]
                
                content_dict = json.loads(json_str)
                
                # Validate required keys
                required_keys = ['what', 'why', 'how', 'realtime_example', 'coding_example']
                for key in required_keys:
                    if key not in content_dict:
                        content_dict[key] = f"Content for {key} not available"
                        
                return content_dict
                
            except json.JSONDecodeError:
                # Fallback: parse manually if JSON parsing fails
                return self._parse_fallback_content(content_text, topic)
                
        except Exception as e:
            return {
                "what": f"Error generating content for {topic}: {str(e)}",
                "why": "Unable to generate content due to API error",
                "how": "Please check your API key and try again",
                "realtime_example": "No example available",
                "coding_example": "# Error: Unable to generate code example"
            }
    
    def _parse_fallback_content(self, content_text: str, topic: str) -> Dict[str, str]:
        """Fallback content parsing if JSON parsing fails"""
        return {
            "what": f"Definition and explanation of {topic}",
            "why": f"Importance and significance of {topic} in AI",
            "how": f"How {topic} works and its key processes",
            "realtime_example": f"Real-world application of {topic}",
            "coding_example": f"# Python example for {topic}\nprint('Example code here')"
        }
    
    def format_content_for_display(self, content_dict: Dict[str, str]) -> str:
        """
        Format the structured content for display
        
        Args:
            content_dict (Dict[str, str]): The structured content dictionary
            
        Returns:
            str: Formatted content string
        """
        formatted_content = f"""
# AI Topic Content

## 🤔 What?
{content_dict.get('what', 'Not available')}

## 🎯 Why?
{content_dict.get('why', 'Not available')}

## ⚙️ How?
{content_dict.get('how', 'Not available')}

## 🌍 Real-time Example
{content_dict.get('realtime_example', 'Not available')}

## 💻 Coding Example
```python
{content_dict.get('coding_example', '# No code example available')}
```
"""
        return formatted_content

# Test function
def test_generator():
    """Test the content generator"""
    try:
        # For testing, we'll use a placeholder API key
        generator = AgenticContentGenerator("test-key")
        content = generator.generate_structured_content("Machine Learning")
        formatted = generator.format_content_for_display(content)
        print(formatted)
    except Exception as e:
        print(f"Test failed: {e}")

if __name__ == "__main__":
    test_generator()

