from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool

load_dotenv()

#all the things i want to appear in my output
class ResearchResponse(BaseModel):
      topic: str
      summary: str
      sources : list[str]
      tools_used: list[str]

#set up LLM \ give it to an agent

llm = ChatOpenAI(model = "gpt-4")
#create a parser that will break down the strings i guess
parser =  PydanticOutputParser(pydantic_object = ResearchResponse)

#prompt template
prompt = ChatPromptTemplate.from_messages(
  [
    (
      "system",
      """
      You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
      """,
     ),
     ("placeholder", "{chat_history}"),
     ("human", "{query}"),
     ("placeholder", "{agent_scratchpad}"),
  ]
).partial(format_instructions = parser.get_format_instructions())

#to try the agent make sure everything is fine
tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(
  llm = llm,
  prompt = prompt,
  tools = tools
)
agent_executor = AgentExecutor(agent= agent, tools= tools, verbose = True)
query = input("What can i help you research? ")
raw_response = agent_executor.invoke({"query": query})
print(raw_response)

try:
     structured_response = parser.parse(raw_response.get("output")[0]["text"])
except Exception as e:
      print("Error parsing response", e, "Raw response", raw_response)

#*tools = [search_tool, wiki_tool, save_tool]
#agent = create_tool_calling_agent(
#  llm= llm,
#  prompt = prompt,
#  tools = tools
#)

#agent_executor = AgentExecutor(agent = agent, tools = tools, verbose = True)
#query = input("what can i help you research?")
#raw_response = agent_executor.invoke({"query":query})
#
