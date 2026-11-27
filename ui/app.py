"""
Basic Streamlit Web UI for the Maharashtra GR Legislative Research Assistant.
Currently a placeholder to verify the environment setup.
"""

import streamlit as st


def main() -> None:
    st.set_page_config(
        page_title="Maharashtra GR Research Assistant",
        page_icon="📜",
        layout="wide",
    )

    st.title("📜 Maharashtra GR Legislative Research Assistant")
    st.caption("Version 1 — Home Department (English GRs)")

    st.info("Environment setup is working! We will connect the RAG pipeline here soon.")


if __name__ == "__main__":
    main()