from fastapi import Depends, FastAPI, HTTPException, UploadFile, File
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import crud, models, schemas, security, rag
from .database import SessionLocal, engine

models.Base.metadata.create_all(bind=engine)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    rag.init_rag()

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 15
    thread_id: int | None = None

class QueryResponse(BaseModel):
    answer: str
    sources: list
    thread_id: int

@app.post("/token", response_model=schemas.Token)
async def login_for_access_token(db: Session = Depends(get_db), form_data: OAuth2PasswordRequestForm = Depends()):
    user = security.get_user(db, username=form_data.username)
    if not user or not security.verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = security.create_access_token(
        data={"sub": user.email}
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/users/", response_model=schemas.User)
def create_user(user: schemas.UserCreate, db: Session = Depends(get_db)):
    db_user = crud.get_user_by_email(db, email=user.email)
    if db_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    return crud.create_user(db=db, user=user)

@app.get("/threads/", response_model=list[schemas.Thread])
def read_threads(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    threads = crud.get_threads(db, skip=skip, limit=limit)
    return threads

@app.post("/threads/", response_model=schemas.Thread)
def create_thread_for_user(
    thread: schemas.ThreadCreate, current_user: models.User = Depends(security.get_current_user), db: Session = Depends(get_db)
):
    return crud.create_thread(db=db, thread=thread, user_id=current_user.id)

@app.get("/threads/{thread_id}/messages/", response_model=list[schemas.Message])
def read_messages(
    thread_id: int, skip: int = 0, limit: int = 100, db: Session = Depends(get_db)
):
    messages = crud.get_messages(db, thread_id=thread_id, skip=skip, limit=limit)
    return messages

@app.post("/threads/{thread_id}/messages/", response_model=schemas.Message)
def create_message_for_thread(
    thread_id: int, message: schemas.MessageCreate, current_user: models.User = Depends(security.get_current_user), db: Session = Depends(get_db)
):
    return crud.create_message(db=db, message=message, thread_id=thread_id)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    chunks_processed = await rag.process_and_upload_document(file)
    return {
        "status": "success",
        "chunks_processed": chunks_processed,
        "filename": file.filename
    }

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest, current_user: models.User = Depends(security.get_current_user), db: Session = Depends(get_db)):
    if request.thread_id:
        thread = db.query(models.Thread).filter(models.Thread.id == request.thread_id).first()
        if not thread:
            raise HTTPException(status_code=404, detail="Thread not found")
    else:
        thread = crud.create_thread(db=db, thread=schemas.ThreadCreate(title=request.query), user_id=current_user.id)

    crud.create_message(db=db, message=schemas.MessageCreate(content=request.query, role="user", tokens=0), thread_id=thread.id)
    answer, sources = await rag.search_and_query(request.query, request.top_k)
    crud.create_message(db=db, message=schemas.MessageCreate(content=answer, role="assistant", tokens=0), thread_id=thread.id)
    return QueryResponse(answer=answer, sources=sources, thread_id=thread.id)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "collection_exists": rag.collection_exists()}
