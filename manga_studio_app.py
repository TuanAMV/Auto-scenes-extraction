"""Launch Manga Studio with the release interpreter."""
import multiprocessing
import os

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from A_coreUtils.manga_studio.app import app

    port = int(os.environ.get("MANGA_STUDIO_PORT", "7865"))
    print(f"Manga Studio: http://127.0.0.1:{port}/manga-studio")
    app.run(host="127.0.0.1", port=port, debug=False)

