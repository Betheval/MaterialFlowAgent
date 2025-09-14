# app/main.py
import os
import json
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from starlette.middleware.cors import CORSMiddleware
import requests
from requests.auth import HTTPBasicAuth
from urllib.parse import quote
from urllib.parse import urlencode, quote
from langchain.agents import initialize_agent, AgentType
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ────────────────────────────────────────────────────────────────────────────────
# Settings
# ────────────────────────────────────────────────────────────────────────────────

load_dotenv()


class Settings(BaseSettings):
    BASE_URL: str = Field(default="http://localhost:4004/odata/v4/mflow")
    ODATA_USER: str = Field(default="admin")
    ODATA_PASS: str = Field(default="admin")
    OPENAI_API_KEY: str = Field(default=os.getenv("OPENAI_API_KEY", ""))
    CORS_ORIGINS: str = Field(default="*")  # comma-separated or "*"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

# ────────────────────────────────────────────────────────────────────────────────
# FastAPI
# ────────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="MaterialFlow Agent API", version="1.0.0")

allow_origins = (
    ["*"] if settings.CORS_ORIGINS.strip() == "*"
    else [o.strip() for o in settings.CORS_ORIGINS.split(",")]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ────────────────────────────────────────────────────────────────────────────────
# HTTP session to CAP
# ────────────────────────────────────────────────────────────────────────────────

session = requests.Session()
session.auth = HTTPBasicAuth(settings.ODATA_USER, settings.ODATA_PASS)
session.headers.update({
    "Accept": "application/json",
    "Content-Type": "application/json"
})


def _url(path: str) -> str:
    return f"{settings.BASE_URL.rstrip('/')}/{path.lstrip('/')}"


def _handle_resp(resp: requests.Response) -> Any:
    if resp.status_code >= 400:
        # Try to surface CAP error payload if exists
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text
        raise HTTPException(
            status_code=resp.status_code,
            detail={"error": detail}
        )
    if resp.status_code == 204 or not resp.content:
        return None
    try:
        return resp.json()
    except Exception:
        return resp.text


def _build_url(path: str, params: dict | None = None) -> str:
    base = f"{settings.BASE_URL.rstrip('/')}/{path.lstrip('/')}"
    if not params:
        return base
    # Mantén sin escapar los símbolos OData típicos
    qs = urlencode(params, safe="'(),$:", quote_via=quote)  # <- clave: quote_via=quote
    return f"{base}?{qs}"


def odata_get(path: str, params: dict | None = None):
    r = session.get(_build_url(path, params))
    return _handle_resp(r)


def odata_post(path: str, payload: dict | None = None, params: dict | None = None):
    r = session.post(_build_url(path, params), data=json.dumps(payload or {}))
    return _handle_resp(r)


def odata_patch(path: str, payload: Dict[str, Any]) -> Any:
    r = session.patch(_url(path), data=json.dumps(payload))
    return _handle_resp(r)


# ────────────────────────────────────────────────────────────────────────────────
# Schemas
# ────────────────────────────────────────────────────────────────────────────────

class Question(BaseModel):
    question: str


class AgentAnswer(BaseModel):
    answer: Any


# ────────────────────────────────────────────────────────────────────────────────
# Tools (LangChain)
# ────────────────────────────────────────────────────────────────────────────────

def _filter_eq(field: str, value: str) -> str:
    """Builds a safe OData eq filter for string values (single-quote escape)."""
    safe = value.replace("'", "''")
    return f"{field} eq '{safe}'"


@tool
def get_material(material_name: str) -> Dict[str, Any]:
    """Get material details by exact name."""
    filt = _filter_eq("name", material_name)
    data = odata_get("Materials", params={"$filter": filt})
    return data  # typically {"value":[...]}


@tool
def get_material_stock(material_name: str) -> Dict[str, Any]:
    """Get the stock quantity of a material by its name."""
    filt = _filter_eq("name", material_name)
    data = odata_get("Materials", params={"$filter": filt, "$select": "ID,name,quantity"})
    value = data.get("value", [])
    if not value:
        return {"message": f"Material '{material_name}' not found."}
    row = value[0]
    return {"ID": row.get("ID"), "name": row.get("name"), "quantity": row.get("quantity")}


@tool
def create_new_material(material_name: str, description: str, quantity: int, unitPrice: float) -> str:
    """Create a new material."""
    payload = {
        "name": material_name,
        "description": description,
        "quantity": quantity,
        "unitPrice": unitPrice,
        # TODO: expose as parameters or lookups:
        "category_ID": "036a2a10-34c5-4e13-861f-a77f848d3538",
        "supplier_ID": "5c7a22f3-1edb-48de-b805-995e27c97af5"
    }
    _ = odata_post("Materials", payload)
    return f"✅ Material '{material_name}' created successfully."


@tool
def update_material_price(material_name: str, new_price: float) -> str:
    """Update the unitPrice of a material identified by its name."""
    filt = _filter_eq("name", material_name)
    data = odata_get("Materials", params={"$filter": filt, "$select": "ID,name,unitPrice"})
    value = data.get("value", [])
    if not value:
        return f"❌ Material '{material_name}' not found."
    mat_id = value[0]["ID"]
    odata_patch(f"Materials({mat_id})", {"unitPrice": new_price})
    return f"✅ Updated '{material_name}' price to {new_price}."


@tool
def update_material(material_id: str, **kwargs) -> Dict[str, Any]:
    """Update a material by its ID. Example kwargs: name, description, quantity, unitPrice."""
    data = odata_patch(f"Materials({material_id})", kwargs)
    return data or {"message": "Updated."}


@tool
def create_new_supplier(name: str, contactEmail: str) -> Dict[str, Any]:
    """Create a new supplier."""
    payload = {"name": name, "contactEmail": contactEmail}
    return odata_post("Suppliers", payload)


@tool
def create_new_category(name: str, description: Optional[str] = None) -> Dict[str, Any]:
    """Create a new category."""
    payload = {"name": name}
    if description:
        payload["description"] = description
    return odata_post("Categories", payload)


@tool
def get_purchase_orders() -> Dict[str, Any]:
    """Get all purchase orders (first page)."""
    return odata_get("PurchaseOrder")


@tool
def approve_order(order_id: str) -> Dict[str, Any]:
    """Approve a purchase order by ID (CAP action)."""
    # For CAP actions bound to entity: POST /EntitySet(ID)/Service.action
    return odata_post(f"PurchaseOrder({order_id})/MFlowService.approveOrder")


@tool
def get_inventory_movements() -> Dict[str, Any]:
    """Get all inventory movements (first page)."""
    return odata_get("InventoryMovement")


# ────────────────────────────────────────────────────────────────────────────────
# LLM / Agent
# ────────────────────────────────────────────────────────────────────────────────

llm = ChatOpenAI(
    model="gpt-4.1-nano",
    temperature=0,
    openai_api_key=settings.OPENAI_API_KEY
)

agent = initialize_agent(
    tools=[
        create_new_material,
        update_material_price,
        update_material,
        create_new_supplier,
        create_new_category,
        get_material_stock,
        get_material,
        get_inventory_movements,
        get_purchase_orders,
        approve_order,
    ],
    llm=llm,
    agent=AgentType.OPENAI_FUNCTIONS,
    verbose=True
)


# ────────────────────────────────────────────────────────────────────────────────
# Routes
# ────────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {"message": "MaterialFlow Agent API"}


@app.post("/ask")
def ask_question(q: Question):
    try:
        result = agent.invoke(q.question)
        return {"answer": result}
    except HTTPException:
        raise
    except Exception as e:
        # Surface concise error to client
        raise HTTPException(status_code=500, detail=str(e))
