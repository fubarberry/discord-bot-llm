This Discord bot allows you to chat with an AI, powered by either a local model running in LM Studio or the Google Gemini API. It uses slash commands for easy interaction, including the ability to change the AI's personality on the fly with different system prompts.

## Features

- **Dual Backend Support**: Choose between a local LM Studio server or the Google Gemini API.
- **Gemini Fallback & Overload Protection**: Automatically performs fast bounded retries on transient `503`/`502` server errors, and switches to a fallback model (defaults to `gemini-2.5-flash-lite`) if retries fail, rate limits (`429`) hit, or the primary Time-To-First-Token (TTFT) timeout expires — surfacing the exact fallback reason in the response footer (`-# Fallback model used: <model> (<reason>)`) and `/info`.
- **Streaming TTFT Timeout**: Streams Gemini responses with a Time-To-First-Token (TTFT) timeout so longer grounded or vision replies are not aborted mid-generation once tokens start arriving.
- **Image, Embed & Vision Processing**: Attach images, post links, or reply to messages with images/embeds and mention the bot (e.g. `@YourBotName is this real?`). Reads both embedded images and embed text content (author, title, description, fields, footer) from embedded tweets, link previews, rich bot embeds, and forwarded embeds. Supported natively with Google Gemini API and via local vision models in LM Studio.
- **Image Generation & Editing (`gemini-nano-banana-3`)**: Generate new images, edit an image (or automatically fetch and edit a user's Discord profile picture / PFP when requested), or combine up to 2 attached/replied-to/PFP images via natural `@BotName` prompts (routed automatically by the decision model) or `/imagine`. Includes native RGBA transparent/partially-transparent PNG support, a hard `1K` max resolution cap, default `minimal` thinking level, role/Admin access control (`/imagerole`), per-user bot-tracked daily quotas (`/imagelimit`, not consumed on failure), a 2-image input cap (no message history), and per-user concurrency protection (one generation at a time).
- **Audio & Video Processing (Cost-Safe, Gemini Only, Zero `ffmpeg`)**: Optimized for low-power hosts like Raspberry Pi 3 — uses **zero `ffmpeg`/`ffprobe`/`yt-dlp` subprocesses and zero temporary disk writes**, caps uploads at 25 MB (video) / 20 MB (audio), limits global concurrent media requests to 2, and immediately frees raw bytes from RAM after Gemini Files API upload. Supports attached audio/voice messages (`.ogg`, `.mp3`, `.wav`, `.flac`, `.m4a`, etc.), direct audio/video URLs, uploaded videos, and YouTube links. **Static full-video frame extraction is never used**: videos run in **Agentic Video Mode** (`mediaProcessing: "AGENTIC"` + `MEDIA_RESOLUTION_LOW`), **Audio-Only Mode** (`contentLayers: ["AUDIO"]`), or **Transcript-Only Mode** (`contentLayers: ["TRANSCRIPT"]`, billed as text tokens). When a lower-cost mode is sufficient (e.g., asking for a timestamped transcript), the decision model automatically **downgrades** video processing (`agentic` → `audio_only` / `transcript_only`, or `audio_only` → `transcript_only` — never upgrading past your configured mode or budget saver). Timestamp clipping (`startOffset`/`endOffset`, e.g., `12:00-14:30`, `first 2 minutes`, `at 5:10`) works for `audio_only`, `transcript_only`, and standalone audio. Includes a dedicated media model override (`/videomodel`), cross-user/channel 24h summary cache (`/videocache`, max 50 entries, skips clipped windows), per-user cooldown + daily quotas, optional role gating (`/videorole`, open to Everyone by default), and daily/monthly USD spend circuit breakers (`/budget`: auto-downgrades `agentic` to `audio_only` at 75%, pauses A/V at 100%). If the selected or fallback model does not support Agentic Video Mode, interactive Discord buttons let the user choose **Transcript Only**, **Audio Only**, **Retry on preferred model**, or **Cancel**.
- **Long Output `.md` & Code Attachments (`/longoutput`)**: Replies are attached as an in-memory UTF-8 file (zero disk writes) with a concise inline preview and footers only when they exceed the configured character threshold (default `4000` characters), when the decision model determines the task specifically benefits from an external file (such as writing a complete program/script or transcribing media), or when the user explicitly requests a file. Defaults to `.md` (e.g., `response.md`, `transcript_<title>.md`) so Discord renders headings, formatting, code blocks, and tables natively; standalone single-code-block replies automatically unwrap into native code/data files (`.py`, `.js`, `.json`, `.csv`, `.html`, `.sql`, `.srt`, etc.), and explicit `.txt` requests are honored. Regular replies up to the threshold (e.g., 2,001–4,000 chars) are sent inline across cleanly chunked Discord messages — configurable or disableable (`0`) via `/longoutput`.
- **Decision Routing Model (`gemini-decision-1`)**: Uses a dedicated Gemini decision model (`gemini-decision-1` by default) to inspect incoming text and lightweight attachment/embed/URL metadata before processing, gating whether web search, image processing, audio processing, video processing (plus automatic downgrade-only mode selection between `agentic`, `audio_only`, and `transcript_only`), image generation, and/or external text-file delivery are needed (with automatic fallback to `gemini_fallback_model` or the active provider, plus already-processed warnings to avoid re-sending videos across a conversation train).
- **Configurable Web Grounding Modes**: Choose between **Google Built-in Grounding** (native Gemini Google Search tool, gated by the decision model and automatically falling back to Bot Web Search when on LM Studio), **Bot Web Search** (autonomous DuckDuckGo search + Jina Reader page fetching and summarization), or **Off** (no web access).
- **Slash Commands**: Modern and user-friendly `/` commands with autocomplete.
- **Zero-Overhead API Cost Tracking (`/cost`)**: Reads token and grounding usage metadata already returned by the Gemini / LM Studio APIs (zero extra API calls or latency) and calculates itemized USD costs locally via an in-code Paid Tier pricing table (input text/image/audio/video/cached/tool-use tokens, output response & thinking tokens including video navigation, image generation, decision routing, and grounding/web search).
- **Dynamic Personalities**: Use `/setprompt` to switch the bot's system prompt instantly from a predefined list or with a custom one.
- **Random Prompt Mode**: Use `/random` to have the bot pick a different personality for each reply.
- **Thinking Mode**: Use `/think` to see the bot's thought process (LM Studio only).
- **Easy Startup**: Includes simple startup scripts for both virtual environment and global setups.
- **Background Operation**: Optionally run the bot as a background process with `nohup`, with logs saved to `output.log`.

## Creating and Inviting Your Discord Bot

Before you can run the bot, you need to create a bot application in the Discord Developer Portal and invite it to your server.

1.  **Create a New Application**:
    *   Go to the [Discord Developer Portal](https://discord.com/developers/applications) and log in.
    *   Click the **New Application** button.
    *   Give your application a name (e.g., "My AI Bot") and click **Create**.

2.  **Create a Bot User**:
    *   In your application's dashboard, go to the **Bot** tab on the left-hand menu.
    *   Click the **Add Bot** button and confirm by clicking **Yes, do it!**.

3.  **Get Your Bot Token**:
    *   On the **Bot** tab, you'll see your bot's username and a **Reset Token** button.
    *   Click **Reset Token** and then **Yes, do it!** to reveal your bot's token.
    *   **Copy this token immediately and save it.** This is like a password for your bot, so keep it private. You will need this for the `.env` file later.

4.  **Enable Privileged Intents**:
    *   On the same **Bot** tab, scroll down to the **Privileged Gateway Intents** section.
    *   Enable the **Message Content Intent**. This is required for the bot to read messages.

5.  **Invite the Bot to Your Server**:
    *   Go to the **OAuth2** tab and then click on **URL Generator**.
    *   In the **Scopes** section, check the `bot` and `applications.commands` checkboxes.
    *   In the **Bot Permissions** section that appears, select the following permissions:
        *   **Send Messages**
        *   **Read Message History**
        *   **Use External Emojis**
    *   Scroll down and copy the **Generated URL**.
    *   Paste the URL into your web browser, select the server you want to add the bot to, and click **Authorize**.

Now your bot is in your server and ready to be connected to the code.

## Setup Instructions

1.  **Download Project Files**:
    Save all the project files (`run_bot.py`, `bot.py`, `llm_client.py`, `start.sh`, `start_in_venv.sh`, etc.) into a single folder on your computer.
2.  **Create and Configure the `.env` File**:
    There is a file called `.env.example`. Rename it to `.env` and edit the lines to add your Discord Bot Token and Gemini API Key (if using Gemini).

    By default, the bot is configured to use LM Studio. To use Gemini, comment out the LM Studio lines and uncomment the Gemini lines in your `.env` file.

### 3. Run the Bot

First, if you are using LM Studio, make sure it's running:
- Open LM Studio, select a model, and go to the **Local Server** tab (`<->`).
- Click **Start Server**.

Then, choose one of the following methods to start the bot:

#### Method 1: Using the Startup Scripts (Recommended for Linux/macOS)

The project includes scripts to make starting the bot easy.

**To run in a virtual environment (safest option):**
This script automatically creates a virtual environment, installs dependencies, and runs the bot.
```bash
# Make the script executable (only need to do this once)
chmod +x start_in_venv.sh

# Run the script
./start_in_venv.sh
```

**To run without a virtual environment:**
This script installs dependencies for your user and runs the bot.
```bash
# Make the script executable (only need to do this once)
chmod +x start.sh

# Run the script
./start.sh
```

#### Method 2: Manual Setup (For Windows or other systems)

If you can't use the shell scripts, you can set up and run the bot manually.

1.  **Create and activate a virtual environment (recommended)**:
    ```bash
    # Create the virtual environment
    python -m venv venv

    # Activate it
    # On Windows:
    venv\Scripts\activate
    # On Linux/macOS:
    source venv/bin/activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Start the Bot**:
    ```bash
    python run_bot.py
    ```

If everything is set up correctly, you'll see messages in your terminal indicating the bot has logged in and synced its commands.

### Running the Bot in the Background

To keep the bot running after you close your terminal, you can run it as a background process.

1.  Open your `.env` file.
2.  Find the line `RUN_IN_BACKGROUND="false"` and change it to `RUN_IN_BACKGROUND="true"`.
3.  Run one of the startup scripts (`./start.sh` or `./start_in_venv.sh`).

The bot will now run in the background. All output and errors will be saved to a file named `output.log`.

To stop the bot, simply run the `stop.sh` script:

```bash
./stop.sh
```

## How to Use the Bot

Interact with the bot in your Discord server using these slash commands:

-   `/settings [category]`: Opens an interactive ephemeral settings menu with dropdowns, role pickers, buttons, and modals across 6 tabs (`Overview`, `Prompts & Chat`, `Models & Provider`, `Image Generation`, `Video & Audio`, and `Limits, Cache & Budget`). All users can browse settings and adjust Prompts & Chat / channel history options; Admin-only tabs and controls are read-only for non-admins. Changes auto-save to `settings.json`.
-   `/help`: Shows a list of all available commands.
-   `/listprompts`: Lists all the available preset personalities (system prompts) from the `prompts.json` file.
-   `/reloadprompts`: Hot-reloads all system prompts and profile pictures from `prompts.json` without needing to restart the bot.
-   `/info`: Shows details about the last response generated (LLM provider, model, temperature, grounding status, whether grounding was used, system prompt, random mode, image processing, audio/video mode & dedicated media model, agentic compatibility, durations, role, cooldown, cache count, and budget status).
-   `/cost`: Shows the estimated API cost breakdown for the last generated response (decision model, input text/image/audio/video/cached/tool-use tokens, output response & thinking tokens incl. video navigation, image generation, and grounding/web search) with zero extra API calls or latency.
-   `/temp <0.0 - 2.0>`: Sets the model temperature (Admin only). Default is `0.7`.
-   `/setprompt <name>`: Changes the bot's personality. Start typing a name, and it will autocomplete with available presets. You can also type your own custom prompt directly.
-   `/provider <LM Studio|Gemini>`: Switches the active LLM provider (Admin only). Also available as `/source`.
-   `/model <name>`: Changes the active model name (Admin only, with preset autocomplete for Gemini models).
-   `/decisionmodel <name>`: Changes the Gemini decision routing model used to decide whether web search or image/audio/video processing is needed (Admin only, defaults to `gemini-decision-1`).
-   `/fallbackmodel <name>`: Changes the Gemini fallback model (Admin only, defaults to `gemini-2.5-flash-lite`).
-   `/imagemodel <name>`: Changes the Gemini image generation/editing model (Admin only, defaults to `gemini-nano-banana-3`).
-   `/imagerole [role] [clear]`: Sets or clears the Discord role required for image generation/editing (Admin only; server Admins are always allowed).
-   `/imagelimit <0 - 100>`: Sets the bot-tracked daily image generation limit per user (Admin only; failed generations do not use quota).
-   `/imagethinking <minimal|medium|high>`: Sets the thinking level for image generation (Admin only, defaults to `minimal`).
-   `/imagine <prompt> [transparent] [image] [image2]`: Generates, edits, or combines images (1K max, optional transparent PNG toggle, up to 2 input images).
-   `/videomode <agentic|audio_only|transcript_only|off>`: Sets how video inputs are processed (Admin only; defaults to `agentic`; full static video frame extraction is never allowed; the decision model may automatically downgrade to a lower-cost mode when sufficient).
-   `/videomodel [model]`: Views or sets a dedicated Gemini model override for audio/video requests without changing regular chat `/model` (Admin only; pass `default` to follow `/model`).
-   `/videoduration [local_seconds] [external_seconds] [audio_seconds]`: Views or sets maximum durations (Admin only; defaults: `180s` local, `600s` YouTube, `600s` audio). Clipped sub-windows in `audio_only`/`transcript_only` mode are checked against these caps rather than the full video length.
-   `/videolimit [video_daily] [audio_daily] [cooldown_seconds]`: Views or sets daily per-user limits and per-user cooldown (Admin only; defaults: `5` video, `15` audio, `60s` cooldown; `0` disables; Admins bypass cooldown; failed attempts don't count).
-   `/videorole [role] [clear]`: Restricts audio/video processing to a Discord role (Admin only; open to **Everyone** by default; Admins always allowed).
-   `/budget [daily_usd] [monthly_usd] [reset]`: Views, configures, or resets daily/monthly estimated USD spend circuit breakers (Admin only; `0` disables; auto-downgrades `agentic` to `audio_only` at 75% and pauses audio/video at 100%).
-   `/videocache [clear]`: Views or clears the cross-user/channel 24h media summary cache (Admin only; max 50 entries; clipped sub-windows are not cached).
-   `/longoutput [threshold]`: Views or sets the character threshold above which long replies are attached as an in-memory UTF-8 file (`.md` by default, native code/data extension for standalone code blocks, or `.txt` when explicitly requested) with a short inline preview (Admin only; default `4000`, valid range `500–20000`, `0` disables and splits into multiple messages; also attaches files when the decision model detects a task that specifically benefits from an external file such as writing a program or transcribing media, or when explicitly requested).
-   `/timeout <seconds> [fallback_seconds]`: Sets the Gemini primary Time-To-First-Token (TTFT) timeout and optional secondary fallback timeout (Admin only).
-   `/fallbacktimeout <seconds>`: Sets the Gemini fallback model timeout in seconds (Admin only, defaults to `30.0`).
-   `/random <True|False>`: Toggles using a random prompt for each reply.
-   `/think <True|False>`: Toggles whether the bot shows its thought process (LM Studio only).
-   `/grounding <mode>`: Sets the web grounding mode: **Google Built-in Grounding (Gemini)**, **Bot Web Search (DuckDuckGo + Jina)**, or **Off (No Web Access)**.
-   **Mention the bot**: You can have a conversation with the bot by mentioning it directly (e.g., `@YourBotName What is the capital of France?`) or by pinging an assigned role with less than 5 members (e.g., `@MyAI What is Python?`). Mass mentions like `@everyone` and `@here` are automatically ignored. For large servers (100+ members), set `"enable_members_intent": true` in `settings.json` (and enable Server Members Intent in the Discord Developer Portal) for exact role member counts.
-   **Image Analysis & Verification**:
    - **Reply to an image**: Reply to any message in the channel containing an image or screenshot, mention the bot, and ask your question (e.g., `@YourBotName is this true?` or `@YourBotName what is this?`).
    - **Direct image upload**: Attach an image directly to your message and mention the bot.
    - Works with Google Gemini (free API) and LM Studio (when a vision model such as `Qwen2-VL` or `Llama-3.2-Vision` is loaded).
-   **Audio & Video Analysis (Gemini only, Raspberry Pi 3 friendly)**:
    - Attach a voice message/audio clip, upload a short video (up to 25 MB video / 20 MB audio), or share/reply to a YouTube link and mention the bot (e.g., `@YourBotName summarize this video` or `@YourBotName summarize 12:00-14:30 of this video`).
    - Pure-Python in-memory duration probing handles MP4/WebM/AVI/WAV/FLAC/OGG/MP3, and YouTube watch-page probing rejects live streams, private/unavailable videos, and unverifiable or over-limit durations before calling Gemini — **no `ffmpeg`, `ffprobe`, `yt-dlp`, or temp disk writes required**.
    - Raw media bytes are released from RAM immediately after Gemini Files API upload, and at most 2 media requests execute concurrently across the bot.

## Dynamic System Prompts & Profile Pictures (Webhooks)

Each personality defined in `prompts.json` can have its own dedicated profile picture and display name. When responding in a Discord channel or thread, the bot uses Discord webhooks to post the response with the personality's custom profile picture and username.

### Configuring `prompts.json`

You can define prompts using either the object structure with custom avatars or the legacy plain string format:

```json
{
  "pirate": {
    "prompt": "You are a swashbuckling pirate captain. Answer all questions in a hearty pirate manner, arrr!",
    "avatar_url": "https://example.com/pirate.png",
    "username": "Cap'n Jack"
  },
  "tsundere": {
    "prompt": "You are a tsundere highschool girl...",
    "pfp": "https://example.com/tsundere.png"
  },
  "classic": "You are a standard helpful assistant."
}
```

- **`prompt`** (or `text`, `system_prompt`): The system prompt text sent to the LLM.
- **`avatar_url`** (or `pfp`, `avatar`, `profile_pic`): A public image URL (`http://` or `https://`) for the personality's profile picture. If omitted or empty, the bot's default avatar is used.
- **`username`** (or `name`, optional): The display name used when sending messages. If omitted, the bot's current name is used.

### Permissions & Fallback Behavior

- **Permissions**: Make sure the bot has the **Manage Webhooks** permission in your Discord server/channel.
- **Automatic Fallback**: If the bot lacks webhook permissions, if Discord rejects an avatar URL, or if interacting via DMs (where webhooks are unsupported by Discord), the bot automatically falls back to standard message sending.
- **Hot-Reloading**: Use `/reloadprompts` after editing `prompts.json` to load updated prompts or profile pictures immediately without restarting the bot.