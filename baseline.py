"""논문에서 비교 기준으로 쓴 방식.

게시글 원문으로 비슷한 글 15개를 찾고, LLM 하나가 그중 한 명을 고른다.
검색 문장을 바꾸거나, 역할을 나눠 판단하거나, 다시 찾지 않는다.
"""

import argparse

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from matching_agent.retriever import load_retriever

SYSTEM_PROMPT = """
[Goal]
input_message의 가장 합리적인 매칭 상대를 1명만 candidates로부터 찾아주세요.
candidates 목록은 다른 사용자: 다른 사용자의 메시지 형식으로 이루어져 있습니다.
다른 후보를 임의로 생성해서는 안됩니다.
동일한 메시지를 매칭해서는 안됩니다. Never match the same message with the input
matched message에는 매칭된 상대의 메시지를 넣어주세요.

Output format:
    "matched_username": "상대방의 이름",
    "matched_message": "상대방의 메시지, 그러나 input_message랑 다른지 꼭 확인",
    "reasoning": "매칭된 이유"

[input_message]: {input_message}
[candidates]: {candidates}
"""


class MatchResult(BaseModel):
    matched_username: str
    matched_message: str
    reasoning: str


def match(message: str, username: str = "Guest") -> MatchResult:
    documents = load_retriever(k=15).invoke(message)
    candidates = [
        f"{doc.metadata['User']}: {doc.page_content}"
        for doc in documents
        if doc.metadata["User"] != username
    ]

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT)])
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    chain = prompt | llm.with_structured_output(MatchResult)
    return chain.invoke({"input_message": message, "candidates": candidates})


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description="기준 방식으로 매칭합니다.")
    parser.add_argument("--message", required=True)
    parser.add_argument("--username", default="Guest")
    args = parser.parse_args()

    result = match(args.message, args.username)
    print("고른 상대:", result.matched_username)
    print("고른 글:", result.matched_message)
    print("이유:", result.reasoning)
