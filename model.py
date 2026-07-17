import asyncio
from typing import Literal, Optional, List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
# 1. SWAP OUT OPENAI IMPORT FOR OLLAMA
from langchain_ollama import ChatOllama

# ==========================================
# Schema Definition (Remains Clean & Lightweight)
# ==========================================
class TicketAnalysis(BaseModel):
    intent: Literal["Identity_Management", "HR_Inquiries", "Unknown"] = Field(
        description="Identity_Management = access/passwords. HR_Inquiries = balances/leaves."
    )
    confidence: float

# ==========================================
# Asynchronous Dummy APIs
# ==========================================
async def handle_identity_management(ticket_text: str) -> str:
    await asyncio.sleep(0.05) 
    return "Verification email sent. Please check your inbox to safely reset your credentials."

async def handle_hr_inquiries(ticket_text: str) -> str:
    await asyncio.sleep(0.05)
    return "Your current leave balance is: 14.5 annual days remaining."

async def handle_unknown(ticket_text: str) -> str:
    return "Redirecting to a human support agent."

# ==========================================
# Optimized Routing Engine
# ==========================================
class AsyncTicketRouter:
    def __init__(self):
        # 2. INITIALIZE THE LOCAL MODEL (e.g., qwen2.5 or whatever finished downloading)
        # Setting temperature=0 ensures deterministic categorization responses
        self.llm = ChatOllama(model="qwen2.5", temperature=0.0).with_structured_output(TicketAnalysis)
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert AI ticket router. Classify the support ticket strictly by intent."),
            ("user", "{ticket}")
        ])
        self.chain = self.prompt | self.llm

    async def run_pipeline(self, ticket_text: str) -> dict:
        """Processes a single ticket through classification and API routing concurrently."""
        cleaned = ticket_text.lower().strip()
        if any(kw in cleaned for kw in ["leave balance", "vacation days", "pto balance"]):
            api_response = await handle_hr_inquiries(ticket_text)
            return {"ticket": ticket_text, "intent": "HR_Inquiries", "response": api_response, "cached": True}
        
        try:
            analysis: TicketAnalysis = await self.chain.ainvoke({"ticket": ticket_text})
            
            if analysis.intent == "Identity_Management":
                api_response = await handle_identity_management(ticket_text)
            elif analysis.intent == "HR_Inquiries":
                api_response = await handle_hr_inquiries(ticket_text)
            else:
                api_response = await handle_unknown(ticket_text)
                
            return {"ticket": ticket_text, "intent": analysis.intent, "response": api_response, "cached": False}
            
        except Exception as e:
            return {"ticket": ticket_text, "intent": "Error", "response": f"System error handling ticket: {str(e)}", "cached": False}

    async def process_batch(self, tickets: List[str]):
        tasks = [self.run_pipeline(ticket) for ticket in tickets]
        results = await asyncio.gather(*tasks)
        
        for r in results:
            cache_tag = " [FAST-ROUTE CACHE]" if r["cached"] else ""
            print(f"\nTicket: '{r['ticket']}' -> Detected: {r['intent']}{cache_tag}")
            print(f"System Action: {r['response']}")

if __name__ == "__main__":
    router = AsyncTicketRouter()
    
    test_tickets = [
        "i forgot my password, how to reset it ?",
        "how to see leave balance", 
        "i cant login , as password is incorrect.",
        "Need help tracking my holiday accrual details.", 
        "The desk monitor is flickering."
    ]
    
    asyncio.run(router.process_batch(test_tickets))