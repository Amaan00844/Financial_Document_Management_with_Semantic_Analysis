from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_current_user, require_permission
from app.models.user import User, Role, Permission
from app.schemas.schemas import (
    RoleCreate, RoleOut, AssignRoleRequest, UserOut, PermissionOut,
)

router = APIRouter(tags=["Roles & Permissions"])


# ── Roles ─────────────────────────────────────────────────────────────────────

@router.post("/roles/create", response_model=RoleOut, status_code=201)
def create_role(
    payload: RoleCreate,
    db:      Session = Depends(get_db),
    _:       User    = Depends(require_permission("manage_roles")),
):
    """
    Create a new role with optional permissions.

    Requires 'manage_roles' permission (Admin only).

    Example body:
    {
      "name": "Compliance Officer",
      "description": "Reviews compliance documents",
      "permission_ids": [3, 4]
    }
    """
    if db.query(Role).filter(Role.name == payload.name).first():
        raise HTTPException(status_code=400, detail="Role with this name already exists")

    role = Role(name=payload.name, description=payload.description)

    if payload.permission_ids:
        perms = db.query(Permission).filter(Permission.id.in_(payload.permission_ids)).all()
        if len(perms) != len(payload.permission_ids):
            raise HTTPException(status_code=404, detail="One or more permission IDs not found")
        role.permissions = perms

    db.add(role)
    db.commit()
    db.refresh(role)
    return role


@router.get("/roles", response_model=List[RoleOut])
def list_roles(
    db: Session = Depends(get_db),
    _:  User    = Depends(get_current_user),
):
    """List all available roles and their permissions."""
    return db.query(Role).all()


# ── User ↔ Role assignment ────────────────────────────────────────────────────

@router.post("/users/assign-role", response_model=UserOut)
def assign_role(
    payload: AssignRoleRequest,
    db:      Session = Depends(get_db),
    _:       User    = Depends(require_permission("manage_roles")),
):
    """
    Assign a role to a user.

    Requires 'manage_roles' permission (Admin only).
    Idempotent — assigning an already-assigned role has no effect.
    """
    user = db.query(User).filter(User.id == payload.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    role = db.query(Role).filter(Role.id == payload.role_id).first()
    if not role:
        raise HTTPException(status_code=404, detail="Role not found")

    if role not in user.roles:
        user.roles.append(role)
        db.commit()
        db.refresh(user)

    return user


@router.delete("/users/{user_id}/roles/{role_id}", response_model=UserOut)
def remove_role(
    user_id: int,
    role_id: int,
    db:      Session = Depends(get_db),
    _:       User    = Depends(require_permission("manage_roles")),
):
    """
    Remove a role from a user.

    Requires 'manage_roles' permission (Admin only).
    """
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    role = db.query(Role).filter(Role.id == role_id).first()
    if not role:
        raise HTTPException(status_code=404, detail="Role not found")

    if role in user.roles:
        user.roles.remove(role)
        db.commit()
        db.refresh(user)

    return user


# ── User permission queries ───────────────────────────────────────────────────

@router.get("/users/{user_id}/roles", response_model=List[RoleOut])
def get_user_roles(
    user_id: int,
    db:      Session = Depends(get_db),
    _:       User    = Depends(get_current_user),
):
    """Get all roles assigned to a specific user."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user.roles


@router.get("/users/{user_id}/permissions", response_model=List[PermissionOut])
def get_user_permissions(
    user_id: int,
    db:      Session = Depends(get_db),
    _:       User    = Depends(get_current_user),
):
    """
    Get all effective permissions for a user.

    Returns the union of permissions from all assigned roles.
    Duplicate permissions (from multiple roles) are deduplicated.
    """
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    seen = {}
    for role in user.roles:
        for perm in role.permissions:
            seen[perm.id] = perm
    return list(seen.values())
