"""Streamlit UI for the Context-Aware Chatbot."""

import streamlit as st
from src.chatbot import Chatbot

# Page configuration
st.set_page_config(
    page_title="Context-Aware Chatbot",
    page_icon="💬",
    layout="wide"
)

# Initialize chatbot in session state
if "chatbot" not in st.session_state:
    st.session_state.chatbot = Chatbot(use_ml=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "trained" not in st.session_state:
    st.session_state.trained = False


def main():
    """Main application function."""
    st.title("💬 Context-Aware Chatbot")
    st.markdown("An intelligent chatbot with intent detection, entity extraction, and conversation memory.")
    
    # Sidebar with chatbot info
    with st.sidebar:
        st.header("Chatbot Status")
        status = st.session_state.chatbot.get_status()
        st.write(f"**Name:** {status['name']}")
        st.write(f"**Version:** {status['version']}")
        st.write(f"**Messages:** {status['message_count']}")
        
        st.divider()
        
        # ML Training section
        st.header("🧠 ML Training")
        
        if not st.session_state.trained:
            st.warning("ML models not trained yet!")
            if st.button("📚 Train on SNIPS Data"):
                with st.spinner("Training ML models..."):
                    metrics = st.session_state.chatbot.train_ml_models()
                    st.session_state.trained = True
                    st.success(f"Training complete!")
                    st.write(f"Intent Accuracy: {metrics['intent']['accuracy']:.2%}")
                    st.write(f"Entity Accuracy: {metrics['entity']['accuracy']:.2%}")
        else:
            st.success("✅ ML models trained")
            st.write(f"Intent Accuracy: {st.session_state.chatbot.intent_classifier.is_trained}")
            st.write(f"Entity Accuracy: {st.session_state.chatbot.entity_classifier.is_trained}")
        
        st.divider()
        
        if st.button("🗑️ Clear Conversation"):
            st.session_state.chatbot.reset()
            st.session_state.messages = []
            st.rerun()
    
    # Display conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            
            # Show metadata for user messages
            if message["role"] == "user" and "metadata" in message:
                metadata = message["metadata"]
                with st.expander("🔍 Message Details"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Intent:** {metadata.get('intent', 'N/A')}")
                        st.write(f"**Confidence:** {metadata.get('confidence', 0):.2%}")
                    with col2:
                        entities = metadata.get('entities', {})
                        if entities:
                            st.write("**Entities:**")
                            for etype, ematches in entities.items():
                                if ematches:
                                    values = [e["text"] for e in ematches]
                                    st.write(f"  - {etype}: {', '.join(values)}")
    
    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "metadata": None
        })
        
        # Process through chatbot
        result = st.session_state.chatbot.process(prompt)
        
        # Update metadata for user message
        st.session_state.messages[-1]["metadata"] = {
            "intent": result["intent"],
            "confidence": result["confidence"],
            "entities": result["entities"]
        }
        
        # Add assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"]
        })
        
        # Force rerun to display new messages
        st.rerun()


if __name__ == "__main__":
    main()