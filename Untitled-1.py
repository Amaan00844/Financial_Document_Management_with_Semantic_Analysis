def hash_password(plain: str) -> str:
    plain = plain[:72]   # bcrypt limit
    return pwd_context.hash(plain)