"""
SQLAlchemy ORM models:
  Permission  — individual permission (e.g. "upload_documents")
  Role        — collection of permissions (e.g. "Financial Analyst")
  User        — application user with roles
  Document    — uploaded financial document metadata
"""
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Boolean, DateTime,
    ForeignKey, Table,
)
from sqlalchemy.orm import relationship

from app.core.database import Base

# ── Many-to-many association tables ──────────────────────────────────────────

user_roles = Table(
    "user_roles",
    Base.metadata,
    Column("user_id", Integer, ForeignKey("users.id"), primary_key=True),
    Column("role_id", Integer, ForeignKey("roles.id"), primary_key=True),
)

role_permissions = Table(
    "role_permissions",
    Base.metadata,
    Column("role_id", Integer, ForeignKey("roles.id"), primary_key=True),
    Column("permission_id", Integer, ForeignKey("permissions.id"), primary_key=True),
)


# ── Permission ────────────────────────────────────────────────────────────────

class Permission(Base):
    __tablename__ = "permissions"

    id          = Column(Integer, primary_key=True, index=True)
    name        = Column(String(100), unique=True, nullable=False)  # e.g. "upload_documents"
    description = Column(String(255), nullable=True)

    roles = relationship("Role", secondary=role_permissions, back_populates="permissions")


# ── Role ──────────────────────────────────────────────────────────────────────

class Role(Base):
    __tablename__ = "roles"

    id          = Column(Integer, primary_key=True, index=True)
    name        = Column(String(50), unique=True, nullable=False)   # e.g. "Admin"
    description = Column(String(255), nullable=True)

    users       = relationship("User",       secondary=user_roles,       back_populates="roles")
    permissions = relationship("Permission", secondary=role_permissions, back_populates="roles")


# ── User ──────────────────────────────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id              = Column(Integer, primary_key=True, index=True)
    email           = Column(String(255), unique=True, nullable=False, index=True)
    username        = Column(String(100), unique=True, nullable=False, index=True)
    full_name       = Column(String(255), nullable=True)
    hashed_password = Column(String(255), nullable=False)
    is_active       = Column(Boolean, default=True)
    created_at      = Column(DateTime, default=datetime.utcnow)

    roles     = relationship("Role",     secondary=user_roles, back_populates="users")
    documents = relationship("Document", back_populates="uploader")


# ── Document ──────────────────────────────────────────────────────────────────

class Document(Base):
    __tablename__ = "documents"

    id            = Column(Integer, primary_key=True, index=True)
    title         = Column(String(500), nullable=False)
    company_name  = Column(String(255), nullable=True)
    document_type = Column(String(50),  nullable=False)   # invoice | report | contract
    file_path     = Column(String(1000), nullable=False)
    file_name     = Column(String(500),  nullable=False)
    file_size     = Column(Integer, nullable=True)         # bytes
    uploaded_by   = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at    = Column(DateTime, default=datetime.utcnow)
    is_indexed    = Column(Boolean, default=False)         # True once indexed in Qdrant

    uploader = relationship("User", back_populates="documents")
