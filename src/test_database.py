from src.database import initialize_database, start_session

initialize_database()

session_id = start_session()

print("Database created successfully!")
print("Test session ID:", session_id)