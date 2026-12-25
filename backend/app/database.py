
# Manage SQLite database operations for storing and retrieving plant disease predictions.

import sqlite3

from pathlib import Path


# Locate the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define the database directory and database file.
DATABASE_DIR = PROJECT_ROOT / "database"

DATABASE_PATH = DATABASE_DIR / "predictions.db"


# Create a database connection.
def get_connection():

    # Ensure that the database directory exists.
    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Connect to the SQLite database.
    connection = sqlite3.connect(DATABASE_PATH)

    # Return database rows as dictionary-like objects.
    connection.row_factory = sqlite3.Row

    return connection


# Initialize the database and create the prediction history table.
def init_db():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # Create the table if it does not already exist.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                predicted_disease TEXT NOT NULL,

                confidence REAL NOT NULL,

                image_name TEXT NOT NULL,

                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

            )
        """)

        connection.commit()

        print("SQLite database initialized successfully!")

        print("Database location:", DATABASE_PATH)

    finally:

        connection.close()


# Save a new prediction record in the database.
def save_prediction(
    predicted_disease,
    confidence,
    image_name
):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # Insert prediction details into the database.
        cursor.execute("""

            INSERT INTO predictions (

                predicted_disease,

                confidence,

                image_name

            )

            VALUES (?, ?, ?)

        """, (

            predicted_disease,

            confidence,

            image_name

        ))

        # Get the ID of the newly inserted record.
        prediction_id = cursor.lastrowid

        connection.commit()

        return prediction_id

    finally:

        connection.close()


# Retrieve recent prediction records from the database.
def get_prediction_history(limit=50):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # Fetch the latest prediction records first.
        cursor.execute("""

            SELECT

                id,

                predicted_disease,

                confidence,

                image_name,

                created_at

            FROM predictions

            ORDER BY id DESC

            LIMIT ?

        """, (limit,))

        rows = cursor.fetchall()

        # Convert database rows into Python dictionaries.
        history = [

            dict(row)

            for row in rows

        ]

        return history

    finally:

        connection.close()


# Retrieve one prediction record using its ID.
def get_prediction_by_id(prediction_id):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""

            SELECT *

            FROM predictions

            WHERE id = ?

        """, (prediction_id,))

        row = cursor.fetchone()

        if row is None:

            return None

        return dict(row)

    finally:

        connection.close()
