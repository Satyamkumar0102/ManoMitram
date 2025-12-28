# classifier_integration.py
try:
    from topic_classifier import classify_text   # sklearn version (if available)
except Exception:
    from topic_classifier_nb import classify_text  # fallback NB implementation

def route_message(user_id, message, db_connection=None):
    topic = classify_text(message)
    # store routing info if db_connection provided
    if db_connection:
        # simple example using psycopg2 or any db cursor
        cur = db_connection.cursor()
        cur.execute(
            "INSERT INTO message_topics (user_id, message, topic) VALUES (%s, %s, %s)",
            (user_id, message, topic)
        )
        db_connection.commit()
    # return topic to upstream pipeline
    return topic
