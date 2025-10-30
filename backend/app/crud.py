from sqlalchemy.orm import Session
from passlib.context import CryptContext

from . import models, schemas

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def get_password_hash(password):
    return pwd_context.hash(password)

def get_user_by_email(db: Session, email: str):
    return db.query(models.User).filter(models.User.email == email).first()

def create_user(db: Session, user: schemas.UserCreate):
    hashed_password = get_password_hash(user.password)
    db_user = models.User(email=user.email, hashed_password=hashed_password)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

def get_threads(db: Session, skip: int = 0, limit: int = 100):
    return db.query(models.Thread).offset(skip).limit(limit).all()

def create_thread(db: Session, thread: schemas.ThreadCreate, user_id: int):
    db_thread = models.Thread(**thread.dict(), owner_id=user_id)
    db.add(db_thread)
    db.commit()
    db.refresh(db_thread)
    return db_thread

def get_messages(db: Session, thread_id: int, skip: int = 0, limit: int = 100):
    return db.query(models.Message).filter(models.Message.thread_id == thread_id).offset(skip).limit(limit).all()

def create_message(db: Session, message: schemas.MessageCreate, thread_id: int):
    db_message = models.Message(**message.dict(), thread_id=thread_id)
    db.add(db_message)
    db.commit()
    db.refresh(db_message)
    return db_message
