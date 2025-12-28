"""
models_rag_enabled.py
Full SQLAlchemy ORM + helper functions for ManoMitram (RAG-ready)
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
import re, hashlib, uuid

from sqlalchemy import (
    Float, ForeignKey, create_engine, func, Index, CheckConstraint
)
from sqlalchemy import text as sa_text

from sqlalchemy.orm import (
    declarative_base, relationship, sessionmaker, Mapped, mapped_column
)

from sqlalchemy.dialects.postgresql import UUID, JSONB, TIMESTAMP, CITEXT

from config import DATABASE_URL

# ============================================================
# DATABASE SETUP
# ============================================================

Base = declarative_base()
engine = create_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

# ============================================================
# USER + CONVERSATION MODELS
# ============================================================

class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True,
        server_default=sa_text("gen_random_uuid()")
    )
    name: Mapped[str] = mapped_column(nullable=False)
    email: Mapped[str] = mapped_column(CITEXT, unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now()
    )

    conversations: Mapped[List["Conversation"]] = relationship(
        "Conversation", back_populates="user", cascade="all, delete-orphan"
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True,
        server_default=sa_text("gen_random_uuid()")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE")
    )
    title: Mapped[str] = mapped_column(
        nullable=False, server_default=sa_text("'New chat'")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now()
    )

    user = relationship("User", back_populates="conversations")
    messages = relationship(
        "Message", back_populates="conversation",
        cascade="all, delete-orphan"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True,
        server_default=sa_text("gen_random_uuid()")
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE")
    )
    role: Mapped[str] = mapped_column(nullable=False)
    content: Mapped[str] = mapped_column(nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now()
    )

    conversation = relationship("Conversation", back_populates="messages")

# ============================================================
# RAG DOCUMENT MODELS
# ============================================================

class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True,
        server_default=sa_text("gen_random_uuid()")
    )
    title: Mapped[str] = mapped_column(nullable=False)
    source: Mapped[str] = mapped_column(nullable=False)
    author: Mapped[Optional[str]] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now()
    )
    trust_score: Mapped[float] = mapped_column(
        Float, nullable=False, server_default=sa_text("0.75")
    )
    region: Mapped[Optional[str]] = mapped_column(nullable=True)
    sensitivity: Mapped[str] = mapped_column(
        nullable=False, server_default=sa_text("'public'")
    )

    chunks: Mapped[List["DocChunk"]] = relationship(
        "DocChunk", back_populates="document", cascade="all, delete-orphan"
    )


class DocChunk(Base):
    __tablename__ = "doc_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True,
        server_default=sa_text("gen_random_uuid()")
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE")
    )

    chunk_index: Mapped[int] = mapped_column(nullable=False)
    text: Mapped[str] = mapped_column(nullable=False)
    summary: Mapped[Optional[str]] = mapped_column(nullable=True)
    tags: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    trust_score: Mapped[float] = mapped_column(
        Float, nullable=False, server_default=sa_text("0.75")
    )
    region: Mapped[Optional[str]] = mapped_column(nullable=True)
    sensitivity: Mapped[str] = mapped_column(
        nullable=False, server_default=sa_text("'public'")
    )
    embedding_id: Mapped[Optional[str]] = mapped_column(nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now()
    )

    document = relationship("Document", back_populates="chunks")


class RetrievalAudit(Base):
    __tablename__ = "retrieval_audit"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True))
    turn_index: Mapped[Optional[int]] = mapped_column(nullable=True)
    query_text: Mapped[Optional[str]] = mapped_column(nullable=True)
    retrieved_chunk_ids: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now()
    )


# ============================================================
# USER HELPERS (LOGIN, SIGNUP, CHAT)
# ============================================================

def get_user_by_email(email: str):
    with SessionLocal() as s:
        return s.query(User).filter(User.email == email).one_or_none()


def get_or_create_user_by_email(name: str, email: str, password_hash: str):
    with SessionLocal() as s:
        user = s.query(User).filter(User.email == email).one_or_none()
        if user:
            return user
        user = User(name=name, email=email, password_hash=password_hash)
        s.add(user)
        s.commit()
        s.refresh(user)
        return user


def create_conversation(user_id: str, title: Optional[str] = None):
    with SessionLocal() as s:
        conv = Conversation(user_id=user_id, title=title or "New chat")
        s.add(conv)
        s.commit()
        s.refresh(conv)
        return conv


def save_message(conversation_id: str, role: str, content: str):
    with SessionLocal() as s:
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content
        )
        s.add(msg)
        s.query(Conversation).filter(
            Conversation.id == conversation_id
        ).update({"updated_at": func.now()})

        s.commit()
        s.refresh(msg)
        return msg


def get_recent_messages(conversation_id: str, limit: int = 10):
    with SessionLocal() as s:
        rows = (
            s.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc())
            .limit(limit).all()
        )
        return list(reversed(rows))


def get_user_conversations(user_id: str):
    """Sidebar conversation list"""
    with SessionLocal() as s:
        convs = (
            s.query(Conversation)
            .filter(Conversation.user_id == user_id)
            .order_by(Conversation.updated_at.desc())
            .all()
        )

        result = []
        for c in convs:
            last_msg = (
                s.query(Message)
                .filter(Message.conversation_id == c.id)
                .order_by(Message.created_at.desc())
                .first()
            )
            last_preview = last_msg.content[:40] + "..." if last_msg else ""
            result.append({"id": str(c.id), "title": c.title, "last": last_preview})
        return result


# ============================================================
# RAG HELPERS (REQUIRED BY llm_client.py)
# ============================================================

def ingest_document_with_chunks(title, source, author, chunks, trust_score=0.9, region=None, sensitivity="public"):
    with SessionLocal() as s:
        doc = Document(
            title=title,
            source=source,
            author=author,
            trust_score=trust_score,
            region=region,
            sensitivity=sensitivity
        )
        s.add(doc)
        s.flush()

        for i, c in enumerate(chunks):
            ck = DocChunk(
                document_id=doc.id,
                chunk_index=c.get("chunk_index", i),
                text=c["text"],
                summary=c.get("summary"),
                tags=c.get("tags"),
                trust_score=c.get("trust_score", trust_score),
                region=c.get("region", region),
                sensitivity=c.get("sensitivity", sensitivity),
                embedding_id=c.get("embedding_id")
            )
            s.add(ck)

        s.commit()
        s.refresh(doc)
        return doc


def log_retrieval(conversation_id, turn_index, query_text, retrieved):
    """Log RAG retrieved chunks for debugging & analytics."""
    with SessionLocal() as s:
        rec = RetrievalAudit(
            conversation_id=conversation_id,
            turn_index=turn_index,
            query_text=query_text,
            retrieved_chunk_ids={"items": retrieved},
        )
        s.add(rec)
        s.commit()
        s.refresh(rec)
        return rec


def get_chunks_by_ids(chunk_ids: List[str]):
    if not chunk_ids:
        return []
    with SessionLocal() as s:
        rows = s.query(DocChunk).filter(DocChunk.id.in_(chunk_ids)).all()
        row_map = {str(r.id): r for r in rows}
        return [row_map[cid] for cid in chunk_ids if cid in row_map]

