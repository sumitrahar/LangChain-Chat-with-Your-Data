from datetime import datetime
from pydantic import BaseModel

class MessageBase(BaseModel):
    content: str
    role: str
    tokens: int

class MessageCreate(MessageBase):
    pass

class Message(MessageBase):
    id: int
    thread_id: int
    created_at: datetime

    class Config:
        orm_mode = True

class Token(BaseModel):
    access_token: str
    token_type: str

class ThreadBase(BaseModel):
    title: str

class ThreadCreate(ThreadBase):
    pass

class Thread(ThreadBase):
    id: int
    owner_id: int
    pinned: bool
    archived: bool
    created_at: datetime
    messages: list[Message] = []

    class Config:
        orm_mode = True

class UserBase(BaseModel):
    email: str

class UserCreate(UserBase):
    password: str

class User(UserBase):
    id: int
    is_active: bool
    threads: list[Thread] = []

    class Config:
        orm_mode = True
