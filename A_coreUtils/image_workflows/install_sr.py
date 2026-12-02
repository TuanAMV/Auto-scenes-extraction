"""Install the verified Windows Vulkan upscaler."""
from ..manga_studio.model_download import install as install_model


def install():
    install_model("sr")


if __name__ == "__main__":
    install()
