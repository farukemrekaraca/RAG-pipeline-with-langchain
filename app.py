from flask import Flask, request, jsonify
from rag_pipeline import load_and_embed_pdf, call_model, update_prompt, get_relevant_chunks, preview_prompt, load_and_embed_webpage, get_all_chunks, get_nth_chunk, delete_collection

app = Flask(__name__)

@app.route("/embed_pdf", methods=["POST"])
def embed_book():
    data = request.get_json()
    pdf_path = data.get("pdf_path")
    collection_name = data.get("collection_name")

    if not pdf_path or not collection_name:
        return jsonify({"error": "Missing pdf_path or collection_name"}), 400

    result = load_and_embed_pdf(pdf_path, collection_name)
    return jsonify(result)

@app.route("/embed_webpage", methods=["POST"])
def embed_webpage():
    data = request.get_json()
    url = data.get("url")
    collection_name = data.get("collection_name")

    if not url or not collection_name:
        return jsonify({"error": "Missing url or collection_name"}), 400

    result = load_and_embed_webpage(url, collection_name)
    return jsonify(result)

@app.route("/call_model", methods=["POST"])
def query_model():
    data = request.get_json()
    question = data.get("question")
    collection_name = data.get("collection_name")

    if not question or not collection_name:
        return jsonify({"error": "Missing question or collection_name"}), 400

    result = call_model(question, collection_name)
    return jsonify(result)


@app.route("/update_prompt", methods=["POST"])
def change_prompt():
    data = request.get_json()
    new_template = data.get("template")

    if not new_template:
        return jsonify({"error": "Missing template"}), 400

    result = update_prompt(new_template)
    return jsonify(result)

@app.route("/get_chunks", methods=["POST"])
def display_chunks():
    data = request.get_json()
    question = data.get("question")
    collection_name = data.get("collection_name")
    k = data.get("k", 3)

    if not question or not collection_name:
        return jsonify({"error": "Missing question or collection_name"}), 400

    result = get_relevant_chunks(question, collection_name, k)
    return jsonify(result)

@app.route("/all_chunks", methods=["POST"])
def display_all_chunks():
    data = request.get_json()
    collection_name = data.get("collection_name")

    if not collection_name:
        return jsonify({"error": "Missing collection_name"}), 400

    result = get_all_chunks(collection_name)
    return jsonify(result)


@app.route("/nth_chunk", methods=["POST"])
def display_nth_chunk():
    data = request.get_json()
    collection_name = data.get("collection_name")
    n = data.get("n")

    if not collection_name or n is None:
        return jsonify({"error": "Missing collection_name or n"}), 400

    try:
        n = int(n)
    except ValueError:
        return jsonify({"error": "n must be an integer"}), 400

    result = get_nth_chunk(collection_name, n)
    return jsonify(result)

@app.route("/preview_prompt", methods=["POST"])
def display_prompt():
    data = request.get_json()
    question = data.get("question")
    collection_name = data.get("collection_name")
    k = data.get("k", 3)

    if not question or not collection_name:
        return jsonify({"error": "Missing question or collection_name"}), 400

    result = preview_prompt(question, collection_name, k)
    return jsonify(result)

@app.route("/delete_collection", methods=["POST"])
def obliterate_collection():
    data = request.get_json()
    collection_name = data.get("collection_name")

    if not collection_name:
        return jsonify({"error": "Missing collection_name"}), 400

    result = delete_collection(collection_name)
    return jsonify(result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)