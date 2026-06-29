import gradio as gr

from test_s0s1s2 import (
    s0_chat,
    s1_chat,
    s2_chat
)

chat_titles = []


def chat(message, system_type, history, sidebar):

    global chat_titles

    if not message.strip():
        return "", history, sidebar

    if history is None:
        history = ""

    # Save title in sidebar
    title = message[:40] + "..." if len(message) > 40 else message

    if title not in chat_titles:
        chat_titles.append(title)

    # ------------------
    # S0
    # ------------------

    if system_type == "S0":

        answer, response_time = s0_chat(message)

    # ------------------
    # S1
    # ------------------

    elif system_type == "S1":

        answer, ids, response_time = s1_chat(message)

        # Backend logging only
        print("\n[S1] Retrieved IDs:", ids)

    # ------------------
    # S2
    # ------------------

    else:

        answer, ids, response_time = s2_chat(message)

        # Backend logging only
        print("\n[S2] Retrieved IDs:", ids)

    # Frontend display
    history += f"""

👤 You:
{message}

🤖 MindBridge:
{answer}

⏱ Response Time: {response_time} sec

------------------------------------------------------------

"""

    sidebar_text = "\n".join(
        [f"• {item}" for item in reversed(chat_titles)]
    )

    return "", history, sidebar_text


def clear_chat():

    return "", ""


def new_chat():

    global chat_titles

    chat_titles = []

    return "", "", ""


with gr.Blocks(
    title="MindBridge",
    theme=gr.themes.Soft()
) as demo:

    with gr.Row():

        # ======================
        # Sidebar
        # ======================

        with gr.Column(scale=1):

            gr.Markdown("""
# 🧠 MindBridge

### Student Wellbeing Assistant
""")

            new_chat_btn = gr.Button(
                "➕ New Chat"
            )

            gr.Markdown("### 💬 Chat History")

            sidebar_history = gr.Textbox(
                lines=12,
                interactive=False,
                show_label=False
            )

            gr.Markdown("### 🔧 System Evaluation")

            system_choice = gr.Dropdown(
                choices=["S0", "S1", "S2"],
                value="S1",
                label="Select System"
            )

            gr.Markdown("""
---
Group G14 Backend Testing
""")

        # ======================
        # Main Area
        # ======================

        with gr.Column(scale=3):

            gr.Markdown("""
# What can I help with?
""")

            conversation = gr.Textbox(
    label="Chat",
    lines=25,
    interactive=False
)

            question = gr.Textbox(
                placeholder="Type your question here...",
                label=""
            )

            with gr.Row():

                send = gr.Button(
                    "🚀 Send",
                    variant="primary"
                )

                clear = gr.Button(
                    "🗑️ Clear Chat"
                )

            send.click(
                fn=chat,
                inputs=[
                    question,
                    system_choice,
                    conversation,
                    sidebar_history
                ],
                outputs=[
                    question,
                    conversation,
                    sidebar_history
                ]
            )

            question.submit(
                fn=chat,
                inputs=[
                    question,
                    system_choice,
                    conversation,
                    sidebar_history
                ],
                outputs=[
                    question,
                    conversation,
                    sidebar_history
                ]
            )

            clear.click(
                fn=clear_chat,
                outputs=[
                    conversation,
                    sidebar_history
                ]
            )

            new_chat_btn.click(
                fn=new_chat,
                outputs=[
                    conversation,
                    sidebar_history,
                    question
                ]
            )

            gr.Examples(
                examples=[
                    ["Why do I feel lonely even when I attend classes every day?"],
                    ["How can I make friends if I am shy at university?"],
                    ["Can support groups help reduce loneliness?"],
                    ["How can a daily routine help with academic stress?"],
                    ["I feel isolated after moving away from home. What should I do?"]
                ],
                inputs=question
            )

demo.launch()