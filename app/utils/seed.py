"""
Database seeder — runs automatically on startup (idempotent).

Creates:
  - 8 default permissions
  - 4 default roles (Admin, Financial Analyst, Auditor, Client)
  - 1 default admin user

Safe to run multiple times — skips already-existing records.
"""
from sqlalchemy.orm import Session
from app.core.database import engine, SessionLocal, Base
from app.models.user import User, Role, Permission
from app.core.security import hash_password


# ── All system permissions ────────────────────────────────────────────────────

ALL_PERMISSIONS = [
    ("full_access",        "Unrestricted access to all system features"),
    ("upload_documents",   "Upload financial documents"),
    ("edit_documents",     "Edit document metadata"),
    ("delete_documents",   "Delete documents and their embeddings"),
    ("view_documents",     "View and download documents"),
    ("review_documents",   "Add audit notes and reviews to documents"),
    ("manage_roles",       "Create roles and assign them to users"),
    ("view_own_documents", "View only documents belonging to own company"),
]

# ── Role → Permission mapping ─────────────────────────────────────────────────

ROLE_PERMISSIONS = {
    "Admin": [
        "full_access",
        "upload_documents",
        "edit_documents",
        "delete_documents",
        "view_documents",
        "review_documents",
        "manage_roles",
        "view_own_documents",
    ],
    "Financial Analyst": [
        "upload_documents",
        "edit_documents",
        "view_documents",
        "view_own_documents",
    ],
    "Auditor": [
        "view_documents",
        "review_documents",
        "view_own_documents",
    ],
    "Client": [
        "view_documents",
        "view_own_documents",
    ],
}

# ── Default admin credentials ─────────────────────────────────────────────────

ADMIN_USERNAME = "admin"
ADMIN_EMAIL    = "admin@financedocs.io"
ADMIN_PASSWORD = "Admin@12345"


def seed(db: Session) -> None:
    """Seed the database with default permissions, roles, and admin user."""

    # 1. Create permissions
    perm_map = {}
    for name, desc in ALL_PERMISSIONS:
        perm = db.query(Permission).filter(Permission.name == name).first()
        if not perm:
            perm = Permission(name=name, description=desc)
            db.add(perm)
            db.flush()
        perm_map[name] = perm

    # 2. Create roles with their permissions
    role_map = {}
    for role_name, perm_names in ROLE_PERMISSIONS.items():
        role = db.query(Role).filter(Role.name == role_name).first()
        if not role:
            role = Role(name=role_name)
            db.add(role)
            db.flush()
        role.permissions = [perm_map[p] for p in perm_names]
        role_map[role_name] = role

    # 3. Create admin user
    admin = db.query(User).filter(User.username == ADMIN_USERNAME).first()
    if not admin:
        admin = User(
            email=ADMIN_EMAIL,
            username=ADMIN_USERNAME,
            full_name="System Administrator",
            hashed_password=hash_password(ADMIN_PASSWORD),
        )
        db.add(admin)
        db.flush()

    if role_map["Admin"] not in admin.roles:
        admin.roles.append(role_map["Admin"])

    db.commit()
    print("✅  Database seeded: permissions, roles, and admin user ready.")
    print(f"    Admin credentials → username: {ADMIN_USERNAME}  password: {ADMIN_PASSWORD}")


if __name__ == "__main__":
    from app.models.user import User, Role, Permission, Document  # noqa: register models
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed(db)
    finally:
        db.close()
