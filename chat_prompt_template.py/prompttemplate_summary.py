import dotenv
from pydantic import BaseModel
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser

dotenv.load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


class MovieSummaryOutput(BaseModel):
    title: str
    genre: List[str]
    summary: str
    release_year: int
    cast: List[str]
    director: Optional[str]
    rating: Optional[float]

parser = PydanticOutputParser(pydantic_object=MovieSummaryOutput)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a professional movie information extractor.

        Extract the following information from the given movie description:

        - title: Name of the movie.
        - genre: List of movie genres.
        - summary: A short summary of the movie in 3-4 lines.
        - release_year: The year the movie was released.
        - cast: List of main actors and actresses.
        - director: Name of the movie director.
        - rating: IMDb rating of the movie, out of 10.

        Instructions:
        - Use simple English.
        - Do not provide unnecessary information.
        - Do not invent missing information.
        - Return an empty list if genre or cast is unavailable.
        - Return null if the director or rating is unavailable.
        - Return the information in the required structured format.

        Output format:
        {format_instructions}
        """
    ),
    (
        "human",
        "Movie description: {movie}"
    )
])

user_input = input("Enter a movie description: ")

formatted_prompt = prompt.format_prompt(
    movie=user_input,
    format_instructions=parser.get_format_instructions()
)

response = model.invoke(formatted_prompt)

parsed_response = parser.parse(
    response.content_blocks[0]["text"]
)

result = parsed_response.model_dump()

print(result)
print(type(result))