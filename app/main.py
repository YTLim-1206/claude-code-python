import argparse
import os
import sys
import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse, unquote

from openai import OpenAI
from app.lsp_client import LSPClient

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")
MODEL = "anthropic/claude-haiku-4.5"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
        },
    }, 
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to"
                    },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file"
                    }
                }, 
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                    "type": "string",
                    "description": "The command to execute"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Skill",
            "description": "Load a skill's instructions into the conversation",
            "parameters": {
                "type": "object",
                "required": ["name"],
                "properties": {
                "name": { "type": "string", "description": "The name of the skill to use" },
                "args": { "type": "string", "description": "Optional arguments for the skill" }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "LSP",
            "description": "Returns the file, line, and character where a symbol is defined.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["goToDefinition"]
                    },
                    "filePath": {
                        "type": "string",
                        "description": "Absolute path, or a path relative to the agent's current working directory."
                    },
                    "line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based line number of the symbol."
                    },
                    "character": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based character offset in UTF-16 code units (same as character count for ASCII)."
                    }
                },
                "required": ["operation", "filePath", "line", "character"]
            }
        }
    },
]

def to_one_based(result): 
    if not result: 
        return "No definition found"
    locations = result if isinstance(result, list) else [result]
    out = []
    for loc in locations: 
        target_uri = loc.get("uri")
        range = loc.get("range")
        path = os.path.relpath(unquote(urlparse(target_uri).path))
        out.append(f"{path}:{range['start']['line'] + 1}:{range['start']['character'] + 1}")
    return "\n".join(out)

def parse_skill_md(path: Path) -> tuple[dict[str, str], str]: 
    text = path.read_text()
    if not text.startswith("---"): 
        return {}, text.strip()
    parts = text.split("---", 2)
    if len(parts) < 3: 
        return {}, text.strip()
    frontmatter: dict[str, str] = {}
    for line in parts[1].splitlines(): 
        if ":" in line: 
            key, value = line.split(":", 1)
            frontmatter[key.strip()] = value.strip()
    return frontmatter, parts[2].strip()

def build_skills_prompt() -> str: 
    prompt = "You have access to the following skills: \n"
    skills_dir = Path(".claude/skills")
    if skills_dir.is_dir(): 
        for subdir in sorted(skills_dir.iterdir()): 
            if not subdir.is_dir(): # avoid error if SKILL.md have contains README file rather than skill folder
                continue
            try: 
                fm, _ = parse_skill_md(subdir/"SKILL.md") # avoid error in testing state where there is no folder present in SKILL.md
            except FileNotFoundError: 
                continue
            skill_name = fm.get("name", subdir.name)
            skill_desc = fm.get("description", "")
            prompt += f"\n- {skill_name}: {skill_desc}"
    prompt += (
        "\n\nIf a skill matches the user's request, call the Skill tool with its name\n"
        "and follow the instructions it returns. "
    )
    return prompt

def resolve_skill_body(skill_name: str, args_str: str = ""): 
    skill_dir = Path(".claude/skills") / skill_name
    skill_md_path = skill_dir / "SKILL.md"
    if not skill_md_path.is_file(): 
        return f"Skill not found: {skill_name}"
    fm, body = parse_skill_md(skill_md_path)
    args_tokens = args_str.split() if args_str else []
    for idx, token in enumerate(args_tokens): 
        body = body.replace(f"$ARGUMENTS[{idx}]", token).replace(f"${idx}", token)
    resolved_body = body.replace("$ARGUMENTS", args_str)
    return fm, resolved_body, skill_dir

def load_skill(skill_name: str, args_str: str = "") -> str: 
    loaded = resolve_skill_body(skill_name, args_str)
    if loaded is None: 
        return f"Skill not found: {skill_name}"
    _, resolved_body, skill_dir = loaded
    header = (
        f"Skill: {skill_name} (located at {skill_dir})\n"
        "Paths in the instructions below are relative to that folder. \n\n"
    )
    return header + resolved_body

def run_bash(command: str, timeout: int = 60) -> str: 
    try: 
        process = subprocess.run(
            command, 
            shell=True, 
            capture_output=True, 
            text=True, 
            timeout=timeout, 
        )
    except subprocess.TimeoutExpired as exc: 
        partial = ((exc.stdout or "") + (exc.stderr or "")).strip()
        return f"Command timed out after {timeout}s.\n{partial}".strip()
    except Exception as exc: 
        return f"Error executing command: {exc}"
    
    output = (process.stdout or "") + (process.stderr or "")
    if process.returncode != 0: 
        return f"Command exited with status {process.returncode}.\n{output}".strip()
    return output

def run_agent_loop(client, messages, tools, lsp_client=None) -> str: 
    opened_uris = set()
    final_content = ""
    while True: 
        kwargs = {"model": MODEL, "messages": messages}
        if tools is not None: 
            kwargs["tools"] = tools
        chat = client.chat.completions.create(**kwargs)

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        # You can use print statements as follows for debugging, they'll be visible when running tests.
        print("Logs from your program will appear here!", file=sys.stderr)

        message = chat.choices[0].message
        message_dict = {"role": message.role, 
                        "content": message.content}
        tool_calls = message.tool_calls or []
        if tool_calls: 
            message_dict["tool_calls"] = [
                {"id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name, 
                        "arguments": tc.function.arguments
                    }}for tc in tool_calls
            ]
            messages.append(message_dict)
            for tc in tool_calls: 
                name = tc.function.name
                tc_args = json.loads(tc.function.arguments)
                if name == "Read": 
                    file_path = tc_args["file_path"]
                    if os.path.isdir(file_path): 
                        messages.append(
                            {"role": "tool", 
                             "tool_call_id": tc.id, 
                             "content": f"Error: {file_path} is a directory, not a file"}
                        )
                    else: 
                        with open(file_path) as f: 
                            messages.append(
                                {"role": "tool",
                                "tool_call_id": tc.id,
                                "content": f.read()}
                            )
                elif name == "Write": 
                    file_path = tc_args["file_path"]
                    parent = os.path.dirname(file_path)
                    if parent: 
                        os.makedirs(parent, exist_ok=True)
                    # or else crash when file_path is "app/notes.txt" and app/ does not exists
                    with open(file_path, "w") as f: 
                        f.write(tc_args["content"])
                    messages.append(
                        {"role": "tool", 
                         "tool_call_id": tc.id, 
                         "content": f"Wrote {file_path}"}
                    )
                elif name == "Bash": 
                    result = run_bash(tc_args["command"])
                    messages.append(
                        {"role": "tool", 
                         "tool_call_id": tc.id, 
                         "content": result}
                    )
                elif name == "Skill": 
                    skill_name = tc_args["name"]
                    args_str = tc_args.get("args", "")
                    loaded = resolve_skill_body(skill_name, args_str)
                    if loaded is None: 
                        result = f"Skill not found: {skill_name}"
                    else: 
                        fm, resolved_body, _ = loaded
                        if fm.get("context") == "fork": 
                            subagent_messages = [{"role": "user", "content": resolved_body}]
                            subagent_answer = run_agent_loop(client, subagent_messages, tools=TOOLS)
                            result = f"Skill {skill_name} ran in a separate context and returned: {subagent_answer}"
                        else: 
                            result = load_skill(skill_name, args_str)
                    messages.append(
                        {"role": "tool", 
                         "tool_call_id": tc.id, 
                         "content": result}
                    )
                elif name == "LSP": 
                    if lsp_client is None: 
                        result = "LSP client is not available"
                    else: 
                        path = Path(tc_args["filePath"]).resolve()
                        uri = path.as_uri()
                        if uri not in opened_uris: 
                            lsp_client.call(
                                "notify",
                                {
                                    "method": "textDocument/didOpen",
                                    "params": {
                                        "textDocument": {
                                            "uri": uri,
                                            "languageId": "python",
                                            "version": 1,
                                            "text": path.read_text()
                                        }
                                    }
                                }
                            )
                            opened_uris.add(uri)
                        res = lsp_client.call(
                            "request", 
                            {
                                "method": "textDocument/definition",
                                "params": {
                                    "textDocument": {"uri": uri},
                                    "position": {"line": tc_args["line"] -1, "character": tc_args["character"] -1}
                                }
                            }
                        )
                        result = to_one_based(res)
                    messages.append(
                        {"role": "tool", 
                         "tool_call_id": tc.id, 
                         "content": result}
                    )
                else: 
                    messages.append(
                        {"role": "tool", 
                         "tool_call_id": tc.id, 
                         "content": f"Unknown tool: {name}"}
                    )
        else: 
            messages.append(message_dict)
            final_content = message.content or ""
            break

    return final_content

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    user_prompt = args.p
    tokens = user_prompt.split()
    invoked = []

    i=0
    while i < len(tokens) and tokens[i].startswith("/"): 
        skill_name = tokens[i][1:]
        skill_md_path = Path(".claude/skills") / skill_name / "SKILL.md"
        if not skill_md_path.is_file(): 
            break
        invoked.append(skill_name)
        i += 1
    args_str = " ".join(tokens[i:])

    lsp_client = LSPClient.from_environment()
    if lsp_client: 
        print("LSP client connected", file=sys.stderr)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "system", "content": build_skills_prompt()}]
    if invoked: 
        for skill_name in invoked: 
            messages.append({"role": "user", "content": load_skill(skill_name, args_str)})
    else: 
        messages.append({"role": "user", "content": user_prompt})

    final_output = run_agent_loop(client, messages, tools=TOOLS, lsp_client=lsp_client)
    if final_output: 
        print(final_output)


if __name__ == "__main__":
    main()
