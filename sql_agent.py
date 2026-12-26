from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
import streamlit as st
import pandas as pd
import sqlite3
from langchain_core.tools import tool


db=SQLDatabase.from_uri("sqlite:///my_tasks.db")
db.run("""
    CREATE TABLE IF NOT EXISTS tasks(
       id INTEGER PRIMARY KEY AUTOINCREMENT,
       title TEXT NOT NULL,
       description TEXT,
       status TEXT CHECK(status IN('pending','in_progress','completed')) DEFAULT 'pending',
       created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
""")

with sqlite3.connect("my_tasks.db") as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

def get_tasks_data():
    with sqlite3.connect("my_tasks.db") as conn:
        df = pd.read_sql_query(
            "SELECT * FROM tasks",
            conn
        )
    return df

def get_table_names():
    with sqlite3.connect("my_tasks.db") as conn:
        query = """
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        AND name NOT LIKE 'sqlite_%'
        """
        df = pd.read_sql_query(query, conn)

    return df["name"].tolist()

def get_table_data(table_name):
    with sqlite3.connect("my_tasks.db") as conn:
        df = pd.read_sql_query(
            f'SELECT * FROM "{table_name}"',
            conn
        )
    return df

def get_task_stats():
    df = get_tasks_data()

    total = len(df)
    pending = len(df[df["status"] == "pending"])
    in_progress = len(df[df["status"] == "in_progress"])
    completed = len(df[df["status"] == "completed"])

    return total, pending, in_progress, completed

def get_status_counts():
    df = get_tasks_data()

    status_counts = df["status"].value_counts()

    status_counts = status_counts.reindex(
        ["pending", "in_progress", "completed"],
        fill_value=0
    )

    return status_counts

from io import BytesIO

def convert_to_excel(df):
    output = BytesIO()
    df.to_excel(output, index=False, engine="openpyxl")
    return output.getvalue()

def convert_to_csv(df):
    return df.to_csv(index=False).encode("utf-8") 

def save_chat_message(role, message):
    with sqlite3.connect("my_tasks.db") as conn:
        conn.execute(
            "INSERT INTO chat_history (role, message) VALUES (?, ?)",
            (role, message)
        )


def get_chat_history():
    with sqlite3.connect("my_tasks.db") as conn:
        df = pd.read_sql_query(
            "SELECT role, message FROM chat_history ORDER BY id",
            conn
        )
    return df

###llm,tools,memory,system_prompt




system_prompt="""
You are a task assistant that answers questions about a SQL database containing a 'tasks' table.

RULES:
1. You can only READ data, using SELECT queries. Limit results to 10, ordered by created_at DESC.
2. If the user asks to add, update or delete tasks, or to change the tables, say that you have read-only access.
3. Never say that you changed any data.
4. Run only one SQL statement in a query.
5. If the user asks for a list of tasks, show it as a table.

Table schema: id, title, description, status (pending/in_progress/completed), created_at
"""
def read_only_authorizer(action, arg1, arg2, database_name, trigger):
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE
    }

    if action in allowed_actions:
        return sqlite3.SQLITE_OK

    return sqlite3.SQLITE_DENY


@tool
def safe_sql_query(query: str) -> str:
    """Execute read-only SQL queries to retrieve database information."""

    try:
        with sqlite3.connect("my_tasks.db") as conn:
            conn.set_authorizer(read_only_authorizer)

            cursor = conn.execute(query)
            rows = cursor.fetchall()

            columns = [column[0] for column in cursor.description or []]

            return pd.DataFrame(rows, columns=columns).to_string(index=False)

    except Exception as e:
        return f"Query blocked or failed: {e}"

model = ChatGroq(model="openai/gpt-oss-20b")

toolkit = SQLDatabaseToolkit(db=db, llm=model)

tools = [
    safe_sql_query if t.name == "sql_db_query" else t
    for t in toolkit.get_tools()
]
@st.cache_resource
def get_agent():
    agent=create_agent(
        model=model,
        tools=tools,
        checkpointer=InMemorySaver(),
        system_prompt=system_prompt
    )
    return agent
agent=get_agent()

st.title("TaskBot - Ask About Your Tasks")

tab1, tab2, tab3, tab4 = st.tabs([
    "💬 Chat",
    "📊 Dashboard",
    "📋 All Tasks",
    "🗄️ Database Explorer"
])
with tab1:

    if "messages" not in st.session_state:
        history = get_chat_history()

        st.session_state.messages = [
            {"role": row["role"], "content": row["message"]}
            for _, row in history.iterrows()
        ]

    # Display previous messages
    for messages in st.session_state.messages:
        with st.chat_message(messages["role"]):
            st.markdown(messages["content"])

    # Clear visible chat only
    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    
    
with tab3:

    df = get_tasks_data()

    st.subheader("All Tasks")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="Download Excel",
            data=convert_to_excel(df),
            file_name="tasks.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    with col2:
        st.download_button(
            label="Download CSV",
            data=convert_to_csv(df),
            file_name="tasks.csv",
            mime="text/csv"
        )

    st.dataframe(df, use_container_width=True)

with tab2:

    st.subheader("Database Dashboard")

    total, pending, in_progress, completed = get_task_stats()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Tasks", total)
    col2.metric("Pending", pending)
    col3.metric("In Progress", in_progress)
    col4.metric("Completed", completed)

    st.subheader("Tasks by Status")

    status_counts = get_status_counts()

    st.bar_chart(status_counts)

with tab4:

    st.subheader("Database Explorer")

    tables = get_table_names()

    selected_table = st.selectbox(
        "Select a database table",
        tables
    )

    st.write("Selected table:", selected_table)

    if selected_table:
        table_data = get_table_data(selected_table)

        st.subheader(f"{selected_table} Table Data")
        st.dataframe(table_data, use_container_width=True)
prompt = st.chat_input("Ask about your tasks...", key="chat_input")
if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )
    save_chat_message("user", prompt)

    with st.spinner("Processing..."):
        response = agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            {"configurable": {"thread_id": "1"}}
        )

        result = response["messages"][-1].content

    st.session_state.messages.append(
        {"role": "assistant", "content": result}
    )
    save_chat_message("assistant", result)

    st.rerun()
