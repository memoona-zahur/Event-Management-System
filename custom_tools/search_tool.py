import os

from agents import function_tool
from tavily import TavilyClient
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

@function_tool
def live_search(user_query: str) -> dict:
    """
    # Description:
    The `search_tool` is responsible for performing live web searches specifically 
    for event management companies, planners, and related services based on a given query.
    It retrieves structured details from relevant websites and ensures that the user receives
    clear, actionable information.

# Parameters:
    query (str): A natural language search query containing event details such as 
                 event type, location, guest count, or specific requirements.

# Returns:
    dict: A structured JSON-like dictionary containing a list of event management companies.
          Each entry must include the following fields:
          
          - company_name (str): Name of the event management company.
          - location (str): The operating city or region of the company.
          - services_offered (list[str]): A list of services provided (e.g., catering, decorations, photography).
          - estimated_pricing (str): Package or pricing details, if available.
          - website (str): The official website URL of the company (mandatory).
          - contact_info (str): Phone number or email address, if available.

# Example Output:
    {
        "search_results": [
            {
                "company_name": "Royal Weddings & Events",
                "location": "Lahore",
                "services_offered": ["Catering", "Decorations", "Venue Management"],
                "estimated_pricing": "Starting from 10,00,000 PKR",
                "website": "https://royalweddings.pk",
                "contact_info": "+92-300-1234567"
            },
            {
                "company_name": "Elite Event Planners",
                "location": "Lahore",
                "services_offered": ["Food", "Stage Setup", "Photography"],
                "estimated_pricing": "Packages from 7,50,000 PKR",
                "website": "https://eliteevents.com",
                "contact_info": "+92-333-9876543"
            }
        ]
    }

# Notes:
    - The tool must always return valid and real company data.
    - The "website" field is mandatory for every result.
    - Results should be accurate, relevant, and directly related to event management services.
    """
    tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
    response = tavily_client.search(user_query)
    return response