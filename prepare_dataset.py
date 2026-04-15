"""
Script to prepare the dataset.
Downloads a public domain English text from Project Gutenberg (Pride and Prejudice by Jane Austen).
Falls back to generating a synthetic dataset if download fails.
"""
import os
import urllib.request
import re


def download_gutenberg_text(url, save_path):
    """Download text from Project Gutenberg."""
    print(f"Downloading from {url}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as response:
            text = response.read().decode("utf-8")
        print(f"Downloaded {len(text)} characters.")
        return text
    except Exception as e:
        print(f"Download failed: {e}")
        return None


def extract_gutenberg_body(text):
    """Extract the main body of a Gutenberg text (strip header/footer)."""
    start_markers = ["*** START OF THE PROJECT GUTENBERG", "*** START OF THIS PROJECT GUTENBERG"]
    end_markers = ["*** END OF THE PROJECT GUTENBERG", "*** END OF THIS PROJECT GUTENBERG"]

    start_idx = 0
    for marker in start_markers:
        idx = text.find(marker)
        if idx != -1:
            start_idx = text.find("\n", idx) + 1
            break

    end_idx = len(text)
    for marker in end_markers:
        idx = text.find(marker)
        if idx != -1:
            end_idx = idx
            break

    return text[start_idx:end_idx].strip()


def clean_gutenberg_text(text):
    """Clean the extracted text."""
    # Remove excessive whitespace
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove chapter headings like "CHAPTER I." but keep the text
    text = re.sub(r"Chapter \w+\.?\n", "", text, flags=re.IGNORECASE)
    return text.strip()


def create_synthetic_dataset():
    """Create a synthetic English dataset with 10K+ words as a fallback."""
    paragraphs = [
        "The sun rose slowly over the hills, casting a warm golden light across the valley below. Birds began to sing their morning songs, filling the air with a chorus of melodies. The dew on the grass sparkled like tiny diamonds, catching the first rays of sunlight. A gentle breeze stirred the leaves of the old oak tree that stood at the edge of the meadow.",
        "In the small town of Riverside, life moved at a peaceful pace. The main street was lined with shops that had been there for generations. The bakery opened at five in the morning, and the smell of fresh bread wafted through the streets. Children walked to school in groups, laughing and talking about their adventures from the weekend.",
        "Science has always been a driving force of human progress. From the discovery of fire to the invention of the wheel, each breakthrough has transformed the way we live. In modern times, technology advances at an unprecedented rate. Computers that once filled entire rooms now fit in our pockets, connecting us to a world of information at our fingertips.",
        "The ocean stretched endlessly before her, a vast expanse of blue that met the sky at the horizon. Waves rolled in rhythmically, their white crests catching the sunlight before crashing onto the sandy shore. Seagulls circled overhead, their cries mixing with the sound of the surf. She took a deep breath of the salty air and felt a sense of peace wash over her.",
        "Education is the foundation upon which societies are built. Through learning, individuals gain the knowledge and skills necessary to contribute to their communities. Schools and universities serve as centers of intellectual growth, where ideas are exchanged and new discoveries are made. The pursuit of knowledge is a lifelong journey that enriches both the individual and society as a whole.",
        "The forest was ancient, its trees towering high above the ground. Moss covered the trunks and rocks, creating a carpet of green that stretched in every direction. Sunlight filtered through the canopy, creating patterns of light and shadow on the forest floor. The air was cool and fresh, filled with the earthy scent of decomposing leaves and the distant sound of a stream.",
        "Music has the power to move people in ways that words alone cannot. A beautiful melody can bring tears to the eyes of the listener, while a fast rhythm can make the body move without conscious thought. Throughout history, music has played a central role in human culture, from ancient tribal drums to modern symphonies. It is a universal language that transcends borders and connects people across the world.",
        "The city never slept. Even in the darkest hours of the night, lights flickered in windows, cars moved along the streets, and people walked the sidewalks. The constant hum of activity was like a heartbeat, pulsing with energy and life. Skyscrapers rose into the clouds, their glass facades reflecting the ever changing sky. Every corner held a story, every building a history.",
        "Cooking is both an art and a science. The careful combination of ingredients, the precise control of temperature, and the timing of each step all contribute to the final result. A skilled chef can transform simple ingredients into extraordinary dishes that delight the senses. The kitchen is a place of creativity, where flavors are explored and traditions are both preserved and reinvented.",
        "Travel opens the mind to new perspectives and experiences. Visiting different countries and cultures teaches us about the diversity of human life and the many ways people have adapted to their environments. From the bustling markets of Marrakech to the serene temples of Kyoto, each destination offers unique insights into the human experience. The memories created during travel last a lifetime and shape our understanding of the world.",
        "The history of art reflects the evolution of human thought and expression. From the cave paintings of Lascaux to the digital installations of the present day, artists have always sought to capture the essence of their times. Art challenges us to see the world differently, to question our assumptions, and to feel deeply. Museums and galleries serve as repositories of human creativity, preserving works that inspire generations.",
        "Agriculture has been the backbone of civilization since the earliest settlements. The ability to cultivate crops and raise livestock transformed nomadic tribes into settled communities. Over thousands of years, farming techniques have evolved from simple hand tools to sophisticated machinery. Today, agriculture faces new challenges, including climate change, population growth, and the need for sustainable practices that protect the environment while feeding billions of people.",
        "The night sky has fascinated humanity since the beginning of time. Ancient civilizations mapped the stars, creating constellations and myths to explain the celestial patterns they observed. Modern astronomy has revealed a universe far more vast and complex than our ancestors could have imagined. Galaxies, nebulae, and black holes are just a few of the wonders that await those who look upward with curiosity and wonder.",
        "Literature provides a window into the human soul. Through novels, poetry, and drama, writers explore the full range of human experience, from love and joy to suffering and loss. Great works of literature endure because they speak to universal truths that resonate across time and culture. Reading expands our empathy, allowing us to live countless lives and understand perspectives different from our own.",
        "Architecture shapes the spaces in which we live, work, and play. From the pyramids of Egypt to the modern skyscrapers of New York, buildings reflect the values, technologies, and aspirations of their creators. Good architecture balances form and function, creating spaces that are both beautiful and practical. The design of our built environment has a profound impact on our daily lives and our sense of community.",
        "The development of language is one of humanity greatest achievements. The ability to communicate complex ideas through speech and writing has enabled cooperation on a scale unmatched by any other species. Languages evolve over time, influenced by trade, migration, and cultural exchange. Today, thousands of languages are spoken around the world, each offering a unique perspective on reality and a rich tradition of oral and written expression.",
        "Sports bring people together in a way that few other activities can. Whether playing on a local team or watching a world championship, the shared experience of competition creates bonds that cross social and cultural boundaries. Athletes inspire us with their dedication, skill, and determination. The lessons learned through sports, such as teamwork, perseverance, and fair play, extend far beyond the playing field into every aspect of life.",
        "The invention of the printing press in the fifteenth century revolutionized the spread of knowledge. Before Gutenberg, books were copied by hand, making them rare and expensive. The printing press made books affordable and accessible, leading to an explosion of literacy and learning. This technology laid the groundwork for the Renaissance, the Reformation, and the Scientific Revolution, fundamentally changing the course of human history.",
        "Climate change is one of the most pressing challenges facing the world today. Rising temperatures, melting ice caps, and increasingly severe weather events threaten ecosystems and human communities alike. Scientists warn that without significant action to reduce greenhouse gas emissions, the consequences will be devastating. Addressing this challenge requires global cooperation, innovative technology, and a fundamental shift in how we produce and consume energy.",
        "Philosophy asks the big questions that science alone cannot answer. What is the meaning of life? What is the nature of reality? How should we live? Thinkers from Socrates to Kant to modern philosophers have grappled with these questions, offering frameworks for understanding the world and our place in it. Philosophy teaches critical thinking and logical reasoning, skills that are valuable in every area of life.",
        "The human brain is the most complex organ in the known universe. With approximately one hundred billion neurons, each connected to thousands of others, it creates a network of staggering complexity. The brain controls everything from breathing and heartbeat to thought, emotion, and creativity. Neuroscience is revealing new insights into how this remarkable organ works, offering hope for treatments of neurological disorders and a deeper understanding of what makes us human.",
        "Democracy is a system of government that places power in the hands of the people. Through free and fair elections, citizens choose their leaders and hold them accountable. The principles of democracy include the rule of law, the protection of individual rights, and the separation of powers. While no democracy is perfect, the ideals of democratic governance have inspired movements for freedom and equality around the world.",
        "The internet has transformed nearly every aspect of modern life. Communication, commerce, education, and entertainment have all been revolutionized by the ability to connect instantly with people and information around the globe. Social media has changed how we interact and share ideas, while online learning has made education more accessible than ever before. However, the digital age also presents challenges, including privacy concerns, misinformation, and the digital divide.",
        "Mountains have always held a special place in the human imagination. Their majestic peaks and rugged terrain inspire awe and a sense of adventure. Mountaineering tests the limits of human endurance and courage, while mountain ecosystems support a remarkable diversity of plant and animal life. From the Himalayas to the Rockies, mountains shape weather patterns, provide freshwater resources, and offer some of the most breathtaking landscapes on Earth.",
        "The bonds of friendship are among the most important relationships in human life. True friends support each other through difficult times, celebrate successes, and provide honest feedback. Friendship requires trust, respect, and the willingness to invest time and energy in the relationship. Studies have shown that strong social connections contribute to better mental and physical health, making friendship not just a source of happiness but also a key to well being.",
    ]
    # Repeat and expand to ensure 10K+ words
    full_text = "\n\n".join(paragraphs)
    while len(full_text.split()) < 11000:
        full_text += "\n\n" + "\n\n".join(paragraphs)

    return full_text


def prepare_dataset(save_dir="data"):
    """Prepare the dataset and save to file."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "dataset.txt")

    # Try downloading Pride and Prejudice from Project Gutenberg
    url = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"
    raw_text = download_gutenberg_text(url, save_path)

    if raw_text:
        text = extract_gutenberg_body(raw_text)
        text = clean_gutenberg_text(text)
    else:
        print("Using synthetic dataset as fallback...")
        text = create_synthetic_dataset()

    # Ensure we have 10K+ words
    word_count = len(text.split())
    print(f"Dataset word count: {word_count}")

    if word_count < 10000:
        print("WARNING: Dataset has fewer than 10K words. Augmenting...")
        while len(text.split()) < 10000:
            text += "\n\n" + text[:5000]

    # Save
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Dataset saved to {save_path}")
    print(f"Total characters: {len(text)}")
    print(f"Total words: {len(text.split())}")
    return save_path


if __name__ == "__main__":
    prepare_dataset()
