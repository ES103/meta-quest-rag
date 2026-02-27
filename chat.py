"""
💬 CLI Chat Interface
======================
A rich terminal chat interface for asking questions about the Meta Quest 3 manual.

Usage:
    python chat.py

Commands:
    exit / quit  — End the chat session
    clear        — Clear conversation history
    sources      — Toggle showing source chunks (on by default)
"""

import sys
from langchain_core.messages import HumanMessage, AIMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule

from rag_chain import ask

# ─── Setup ────────────────────────────────────────────────────────────────────

console = Console()
chat_history: list = []
show_sources = True


def print_banner():
    """Display the welcome banner."""
    banner = Text()
    banner.append("🥽 Meta Quest 3 Manual — RAG Chat\n", style="bold bright_cyan")
    banner.append("━" * 42 + "\n", style="dim")
    banner.append("Ask anything about your Meta Quest 3!\n\n", style="white")
    banner.append("Commands:\n", style="bold yellow")
    banner.append("  exit     ", style="bold green")
    banner.append("— End the chat\n", style="dim")
    banner.append("  clear    ", style="bold green")
    banner.append("— Reset conversation history\n", style="dim")
    banner.append("  sources  ", style="bold green")
    banner.append("— Toggle source display\n", style="dim")

    console.print(Panel(banner, border_style="bright_cyan", padding=(1, 2)))
    console.print()


def format_sources(context) -> str:
    """Format source documents for display."""
    if not context:
        return "No sources retrieved."

    lines = []
    for i, doc in enumerate(context, 1):
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "unknown")
        # Truncate long content for display
        content = doc.page_content[:200].replace("\n", " ")
        if len(doc.page_content) > 200:
            content += "..."
        lines.append(f"  [{i}] Page {page} — {content}")

    return "\n".join(lines)


def chat_loop():
    """Main chat loop."""
    global chat_history, show_sources

    print_banner()

    while True:
        # Get user input
        try:
            console.print("[bold bright_green]You:[/] ", end="")
            user_input = input().strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n\n👋 Goodbye!")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.lower() in ("exit", "quit", "q"):
            console.print("\n👋 Goodbye! Happy exploring with your Quest 3!")
            break

        if user_input.lower() == "clear":
            chat_history = []
            console.print("[dim]🗑️  Conversation history cleared.[/]\n")
            continue

        if user_input.lower() == "sources":
            show_sources = not show_sources
            state = "ON" if show_sources else "OFF"
            console.print(f"[dim]📄 Source display: {state}[/]\n")
            continue

        # Show thinking indicator
        console.print()
        with console.status("[bold cyan]Thinking...", spinner="dots"):
            try:
                result = ask(user_input, chat_history)
            except FileNotFoundError as e:
                console.print(f"[bold red]{e}[/]\n")
                continue
            except ValueError as e:
                console.print(f"[bold red]{e}[/]\n")
                continue
            except Exception as e:
                console.print(f"[bold red]❌ Error: {e}[/]\n")
                continue

        # Display the answer
        answer = result["answer"]
        console.print(Panel(
            Markdown(answer),
            title="🤖 Assistant",
            title_align="left",
            border_style="bright_cyan",
            padding=(1, 2),
        ))

        # Display sources if enabled
        if show_sources and result["context"]:
            source_text = format_sources(result["context"])
            console.print(Panel(
                source_text,
                title="📄 Sources",
                title_align="left",
                border_style="dim",
                padding=(0, 2),
            ))

        console.print()

        # Update conversation history
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=answer))


def main():
    """Entry point."""
    chat_loop()


if __name__ == "__main__":
    main()
