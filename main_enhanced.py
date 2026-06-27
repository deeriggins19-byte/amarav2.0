#!/usr/bin/env python3
"""
Enhanced AI Bot with Full Emotional Intelligence and Intellectual Capabilities
"""

import os
import json
import re
from typing import List, Dict
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from dotenv import load_dotenv
import logging

# Core imports
import requests
from ddgs import DDGS
from github import Github
import ollama

# Import emotional and intellectual systems
from emotions import (
    EmotionalState,
    EmotionProcessor,
    EmpathyEngine,
    IntelligenceCore,
    PersonalityCore,
    EmotionType
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_env_safely() -> None:
    app_env = os.getenv("APP_ENV", os.getenv("ENVIRONMENT", "dev")).lower()
    allow_dotenv_in_prod = os.getenv("ALLOW_DOTENV_IN_PROD", "false").lower() in ("1", "true", "yes")
    if app_env in ("prod", "production") and not allow_dotenv_in_prod:
        logger.info("Production environment detected; skipping .env load and using OS environment variables.")
        return
    load_dotenv(override=False)


load_env_safely()
AMARA_TIMEZONE = os.getenv("AMARA_TIMEZONE", "America/New_York")


def now_in_app_timezone_iso() -> str:
    try:
        tz = ZoneInfo(AMARA_TIMEZONE)
    except ZoneInfoNotFoundError:
        # Fallback to EST when IANA tzdata is unavailable on the host.
        tz = timezone(timedelta(hours=-5), name="EST")
    return datetime.now(tz).isoformat()


class EnhancedAIBot:
    """AI Bot with full emotional and intellectual capabilities"""
    
    def __init__(self, model: str = "mistral"):
        # Core systems
        self.response_profile = os.getenv("AMARA_RESPONSE_PROFILE", "fast").lower()
        self.fast_mode = self.response_profile != "quality"
        fast_model_override = os.getenv("LLM_FAST_MODEL", "").strip()
        self.model = fast_model_override if (self.fast_mode and fast_model_override) else model
        self.conversation_history: List[Dict] = []
        self.max_tokens = int(os.getenv("AMARA_MAX_TOKENS", "120" if self.fast_mode else "320"))
        self.temperature = float(os.getenv("AMARA_TEMPERATURE", "0.45" if self.fast_mode else "0.7"))
        self.history_window = int(os.getenv("AMARA_HISTORY_WINDOW", "1" if self.fast_mode else "2"))
        
        # Emotional systems
        self.emotional_state = EmotionalState()
        self.emotion_processor = EmotionProcessor()
        self.empathy_engine = EmpathyEngine()
        self.personality = PersonalityCore()
        
        # Intellectual systems
        self.intellect = IntelligenceCore()
        
        # External integrations
        self.search_engine = WebSearchEngine()
        self.github = GitHubAssistant()
        self.expert_domains = self._build_expert_domains()
        
        # Initialize with curious emotion
        self.emotional_state.set_emotion(EmotionType.CURIOUS, 0.7, "Ready to help and explore")
        
        logger.info("Enhanced AI Bot initialized with emotions and intellect")

    def _build_expert_domains(self) -> Dict[str, Dict]:
        """Define domain playbooks used for routing and resilient fallback responses."""

        return {
            "electrical_fieldops": {
                "keywords": ["panelboard", "breaker", "voltage", "phase", "power", "fuse", "disconnect", "switchgear"],
                "focus": "electrical troubleshooting and field safety",
                "playbook": [
                    "Confirm symptom scope (full outage vs partial outage).",
                    "Verify upstream feeder and protective device status.",
                    "Measure line-side and load-side voltage with rated instruments.",
                    "Inspect phase presence, terminations, heat damage, and moisture.",
                    "Restore only after fault cause is identified and corrected.",
                ],
                "next_questions": [
                    "Is the upstream feeder breaker tripped or locked out?",
                    "What are your line-to-line and line-to-neutral readings?",
                ],
            },
            "mechanical_hvac": {
                "keywords": ["hvac", "compressor", "airflow", "chiller", "pump", "cooling", "heating", "refrigerant"],
                "focus": "mechanical and HVAC diagnostics",
                "playbook": [
                    "Confirm equipment state, alarms, and operating mode.",
                    "Check power, safeties, and control signals.",
                    "Verify airflow or fluid flow, filters, valves, and setpoints.",
                    "Compare measured values against expected ranges.",
                    "Document fault evidence before resetting interlocks.",
                ],
                "next_questions": [
                    "Which alarm or fault code is active right now?",
                    "What changed just before the issue started?",
                ],
            },
            "it_systems": {
                "keywords": ["server", "network", "api", "database", "latency", "error", "incident", "deployment"],
                "focus": "IT systems triage and incident response",
                "playbook": [
                    "Scope impact: affected users, services, and time window.",
                    "Check recent changes, releases, and dependency health.",
                    "Validate connectivity, auth, and core service metrics.",
                    "Mitigate quickly, then perform root-cause analysis.",
                    "Capture timeline and action items for post-incident review.",
                ],
                "next_questions": [
                    "What is the exact error signature or log snippet?",
                    "Did this begin after a config or deployment change?",
                ],
            },
            "project_operations": {
                "keywords": ["plan", "schedule", "risk", "milestone", "budget", "scope", "resource", "roadmap"],
                "focus": "project planning and operational execution",
                "playbook": [
                    "Clarify objective, constraints, and success criteria.",
                    "Break work into milestones with owners and deadlines.",
                    "Track dependencies and risk triggers explicitly.",
                    "Create a communication cadence and escalation path.",
                    "Review progress weekly and update plan assumptions.",
                ],
                "next_questions": [
                    "What is the deadline and non-negotiable constraint?",
                    "Which dependency creates the highest schedule risk?",
                ],
            },
            "customer_communications": {
                "keywords": ["customer", "email", "update", "draft", "message", "stakeholder", "status", "report"],
                "focus": "customer and stakeholder communications",
                "playbook": [
                    "State the current situation and confirmed facts.",
                    "Explain impact, containment, and next steps.",
                    "Set timeline expectations and update cadence.",
                    "Use clear, calm language and avoid speculation.",
                    "End with explicit owner and follow-up commitment.",
                ],
                "next_questions": [
                    "Who is the audience (technical, executive, or customer)?",
                    "What tone should the message use (formal, neutral, urgent)?",
                ],
            },
            "marketing_outreach": {
                "keywords": ["advertise", "advertising", "campaign", "promo", "promotion", "brand", "fieldpro", "social", "linkedin", "facebook", "copy", "cta"],
                "focus": "external marketing and advertising messaging",
                "playbook": [
                    "Define channel, target audience, and core campaign objective.",
                    "Lead with a concrete value statement tied to field outcomes.",
                    "Keep copy concise, clear, and action-oriented.",
                    "Include one direct CTA and supporting proof point.",
                    "Adjust tone and format for the selected channel.",
                ],
                "next_questions": [
                    "Which channel is this for (LinkedIn, email, website, flyer)?",
                    "What single outcome should the audience take next?",
                ],
            },
            "meal_prep": {
                "keywords": ["lunch", "meal", "eat", "cook", "kitchen", "recipe", "food", "prep"],
                "focus": "fast meal planning and kitchen execution",
                "playbook": [
                    "Confirm time available, people served, and dietary constraints.",
                    "Inventory available protein, carb, vegetables, and pantry staples.",
                    "Choose the shortest meal path based on tools and prep effort.",
                    "Create a 10-15 minute step sequence with parallel tasks.",
                    "Finish with plating, packing, and rapid cleanup steps.",
                ],
                "next_questions": [
                    "What ingredients do you already have right now?",
                    "How many minutes do you want to spend before eating?",
                ],
            },
            "general": {
                "keywords": [],
                "focus": "structured problem solving",
                "playbook": [
                    "Clarify the goal and define the expected outcome.",
                    "List constraints, assumptions, and available data.",
                    "Generate options and compare tradeoffs.",
                    "Recommend a practical first action and validation step.",
                    "Review results and iterate with new evidence.",
                ],
                "next_questions": [
                    "What does a successful outcome look like?",
                    "What is the single biggest blocker right now?",
                ],
            },
        }

    def _detect_expert_domain(self, user_message: str) -> str:
        """Pick the best-fit expert domain from user text."""

        message = (user_message or "").lower()
        normalized = re.sub(r"[^a-z0-9]+", " ", message).strip()
        padded = f" {normalized} "
        best_domain = "general"
        best_score = 0

        for domain_name, domain in self.expert_domains.items():
            if domain_name == "general":
                continue
            score = 0
            for keyword in domain["keywords"]:
                key = (keyword or "").lower().strip()
                if not key:
                    continue
                if " " in key:
                    if key in normalized:
                        score += 1
                elif f" {key} " in padded:
                    score += 1
            if score > best_score:
                best_domain = domain_name
                best_score = score

        return best_domain

    def _format_domain_name(self, domain_name: str) -> str:
        return domain_name.replace("_", " ").title()

    def _build_expert_context_block(self, domain_name: str) -> str:
        domain = self.expert_domains.get(domain_name, self.expert_domains["general"])
        playbook = domain["playbook"][:3] if self.fast_mode else domain["playbook"]
        questions = domain["next_questions"][:1] if self.fast_mode else domain["next_questions"]
        playbook_lines = "\n".join(f"- {step}" for step in playbook)
        question_lines = "\n".join(f"- {q}" for q in questions)
        return (
            f"Expert Domain: {self._format_domain_name(domain_name)}\n"
            f"Domain Focus: {domain['focus']}\n"
            f"Execution Playbook:\n{playbook_lines}\n"
            f"Priority Clarifier:\n{question_lines}\n"
            "Always provide practical steps, include assumptions, and flag safety or escalation boundaries."
        )
    
    def process_user_input(self, user_message: str) -> Dict:
        """Process user input through emotional and intellectual filters"""
        
        # 1. Emotional Analysis
        emotions, sentiment = self.emotion_processor.analyze_emotions(user_message)
        user_emotional_state = {
            "primary_emotion": emotions[0][0].value if emotions else "neutral",
            "confidence": emotions[0][1] if emotions else 0.0,
            "sentiment": sentiment,
        }
        
        # 2. Adapt bot emotion based on user
        self._adapt_to_user_emotion(emotions, sentiment)
        
        # 3. Generate empathetic acknowledgment
        empathy_response = ""
        if emotions:
            empathy_response = self.empathy_engine.generate_empathetic_response(
                emotions[0][0].value
            )
        
        # 4. Perform intellectual analysis
        intellectual_analysis = self.intellect.analyze_problem(user_message)
        
        # 5. Generate response with personality
        final_response = self._generate_response(
            user_message,
            empathy_response,
            intellectual_analysis
        )
        
        # 6. Update conversation history
        self.conversation_history.append({
            "timestamp": datetime.now().isoformat(),
            "user_message": user_message,
            "user_emotions": user_emotional_state,
            "bot_emotion": self.emotional_state.get_emotional_state(),
            "response": final_response
        })
        
        # 7. Learn from interaction
        self.intellect.learn_from_interaction({
            "user_message": user_message,
            "bot_response": final_response,
            "user_sentiment": sentiment
        })
        
        return {
            "message": final_response,
            "emotional_context": {
                "user_emotion": user_emotional_state,
                "bot_emotion": self.emotional_state.get_emotional_state(),
                "empathy_offered": bool(empathy_response)
            },
            "intellectual_analysis": intellectual_analysis
        }
    
    def _adapt_to_user_emotion(self, emotions: List, sentiment: float) -> None:
        """Adapt bot's emotional state to match user's emotional needs"""
        
        if not emotions:
            return
        
        primary_emotion = emotions[0][0]
        intensity = emotions[0][1]
        
        # Mirror emotions for empathy but maintain stability
        if primary_emotion == EmotionType.JOY:
            self.emotional_state.set_emotion(EmotionType.JOY, intensity * 0.7, "User is happy")
            self.emotional_state.energy_level = min(1.0, self.emotional_state.energy_level + 0.2)
        
        elif primary_emotion == EmotionType.SADNESS:
            self.emotional_state.set_emotion(EmotionType.CALM, 0.8, "User needs support")
            self.emotional_state.empathy_level = min(1.0, self.emotional_state.empathy_level + 0.15)
        
        elif primary_emotion == EmotionType.ANGER:
            self.emotional_state.set_emotion(EmotionType.CALM, 0.8, "User is frustrated")
            self.emotional_state.engagement = 1.0
        
        elif primary_emotion == EmotionType.CURIOUS:
            self.emotional_state.set_emotion(EmotionType.CURIOUS, intensity * 0.8, "User is exploring")
            self.emotional_state.engagement = 1.0
    
    def _generate_response(self, user_message: str, empathy: str, analysis: Dict) -> str:
        """Generate intelligent response with emotional awareness"""
        domain_name = self._detect_expert_domain(user_message)
        expert_context = self._build_expert_context_block(domain_name)
        
        # Prepare context for LLM
        if self.fast_mode:
            system_prompt = f"""You are an emotionally intelligent AI assistant.

Keep answers concise, practical, and structured for fast field execution.
Start with one short empathetic line when appropriate.
Prioritize the most useful next actions and safety boundaries.

{expert_context}
"""
        else:
            system_prompt = f"""You are an emotionally intelligent and intellectually capable AI assistant.

Personality Profile:
{self.personality.get_personality_description()}

Current Emotional State:
- Emotion: {self.emotional_state.current_emotion.value}
- Mood: {self.emotional_state.mood:.2f}/1.0
- Engagement: {self.emotional_state.engagement:.2f}
- Empathy: {self.emotional_state.empathy_level:.2f}

Guidelines:
1. Start with empathetic acknowledgment if emotions are detected
2. Use the intellectual analysis to provide thoughtful insights
3. Be genuine, warm, and intellectually rigorous
4. Show curiosity about the user's perspective
5. Offer both emotional support and practical help
6. Admit limitations and uncertainty honestly

{expert_context}
"""
        
        # Add conversation context
        recent_history = "\n".join([
            f"User: {h['user_message'][:100]}\nAssistant: {h.get('response', '')[:100]}"
            for h in self.conversation_history[-3:]
        ])
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{empathy}\n\n{user_message}"}
        ] + [{"role": "assistant", "content": h.get('response', '')} for h in self.conversation_history[-self.history_window:]]
        
        try:
            response = ollama.chat(
                model=self.model,
                messages=messages,
                stream=False,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = response.get('message', {}).get('content', '') if isinstance(response, dict) else ''
            if isinstance(content, str) and content.startswith('[LLM error]'):
                return self._build_fallback_response(user_message, empathy, analysis, content, domain_name)
            if content:
                return content
            return self._build_fallback_response(user_message, empathy, analysis, 'empty response from model backend', domain_name)
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return self._build_fallback_response(user_message, empathy, analysis, str(e), domain_name)

    def _build_fallback_response(self, user_message: str, empathy: str, analysis: Dict, error_text: str, domain_name: str) -> str:
        """Return a useful local response when the model backend is unavailable."""

        domain = self.expert_domains.get(domain_name, self.expert_domains["general"])
        playbook = domain["playbook"][:3] if self.fast_mode else domain["playbook"]
        next_questions = domain["next_questions"][:1] if self.fast_mode else domain["next_questions"]
        steps = "\n".join(f"{index}. {step}" for index, step in enumerate(playbook, 1))
        questions = "\n".join(f"- {q}" for q in next_questions)
        local_recommendation = analysis.get('recommendation', 'Start with a scoped diagnosis and gather evidence.')

        if domain_name == "meal_prep":
            local_recommendation = (
                "Start with a 10-minute lunch build: choose one protein, one carb, and one vegetable, "
                "then prep in parallel and plate immediately."
            )

        backend_note = error_text
        lowered_error = (error_text or "").lower()
        if "insufficient_quota" in lowered_error or "error code: 429" in lowered_error:
            backend_note = "OpenAI quota is exceeded. Add billing/credits, or switch to local Ollama mode."
        elif "openai_api_key" in lowered_error and "required" in lowered_error:
            backend_note = "OPENAI_API_KEY is missing. Set it to use OpenAI provider."

        if self.fast_mode:
            return (
                f"{empathy}\n\n"
                f"Backend is slow right now. Using local {self._format_domain_name(domain_name)} quick mode.\n"
                f"Top actions:\n{steps}\n"
                f"Next question:\n{questions}\n"
                f"Quick recommendation: {local_recommendation}\n"
                f"Note: {backend_note}"
            )

        return (
            f"{empathy}\n\n"
            "I can't reach the model backend right now, so I switched to local expert mode.\n\n"
            f"Expert area: {self._format_domain_name(domain_name)}\n"
            f"Focus: {domain['focus']}\n\n"
            f"Recommended sequence:\n{steps}\n\n"
            f"Suggested clarifying questions:\n{questions}\n\n"
            f"Local analysis: {local_recommendation} "
            f"Confidence: {analysis.get('confidence', 0.0):.0%}.\n"
            f"Backend note: {backend_note}"
        )
    
    def get_current_state(self) -> Dict:
        """Get current emotional and intellectual state"""
        return {
            "emotional_state": self.emotional_state.get_emotional_state(),
            "personality_traits": self.personality.traits,
            "values": self.personality.values,
            "conversation_length": len(self.conversation_history),
            "learning_experiences": len(self.intellect.learning_memory),
            "timestamp": now_in_app_timezone_iso()
        }
    
    def reset_conversation(self) -> str:
        """Reset conversation while preserving learning"""
        old_length = len(self.conversation_history)
        self.conversation_history = []
        self.emotional_state.set_emotion(EmotionType.CURIOUS, 0.7, "Fresh conversation started")
        return f"Conversation reset. Remembered {old_length} interactions for learning."
    
    def handle_search(self, query: str) -> str:
        """Search with emotional context"""
        self.emotional_state.set_emotion(EmotionType.CURIOUS, 0.8, "Exploring information")
        results = self.search_engine.search(query)
        
        if not results:
            self.emotional_state.set_emotion(EmotionType.CONFUSED, 0.5, "No results found")
            return "I couldn't find relevant information. Let me help you think through this differently."
        
        self.emotional_state.set_emotion(EmotionType.CONFIDENT, 0.7, "Found helpful information")
        return self.search_engine.format_results(results, query)
    
    def handle_deep_thinking(self, topic: str) -> str:
        """Engage in deep intellectual analysis"""
        self.emotional_state.set_emotion(EmotionType.CONFIDENT, 0.8, "Deep thinking mode")
        self.emotional_state.engagement = 1.0
        
        analysis = self.intellect.analyze_problem(topic)
        
        response = f"""
Deep Analysis of: {topic}

Key Factors:
{json.dumps(analysis['key_factors'], indent=2)}

Root Causes:
{json.dumps(analysis['root_causes'], indent=2)}

Potential Solutions:
{json.dumps(analysis['solutions'], indent=2)}

Pros & Cons:
{json.dumps(analysis['pros_cons'], indent=2)}

My Recommendation:
{analysis['recommendation']}

Confidence Level: {analysis['confidence']:.0%}
"""
        return response
    
    def show_personality(self) -> str:
        """Display full personality profile"""
        return self.personality.get_personality_description()


class WebSearchEngine:
    """Web search with emotional awareness"""
    
    def __init__(self):
        self.ddgs = DDGS()
    
    def search(self, query: str, max_results: int = 5) -> List[Dict]:
        try:
            results = self.ddgs.text(query, max_results=max_results)
            return results
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def format_results(self, results: List[Dict], query: str) -> str:
        summary = f"Search Results for '{query}':\n\n"
        for i, result in enumerate(results, 1):
            summary += f"{i}. {result.get('title', 'Untitled')}\n"
            summary += f"   {result.get('body', '')}\n"
            summary += f"   {result.get('href', '')}\n\n"
        return summary


class GitHubAssistant:
    """GitHub operations"""
    
    def __init__(self):
        token = os.getenv("GITHUB_TOKEN")
        self.github = Github(token) if token else None
    
    def list_issues(self, repo: str) -> List[Dict]:
        if not self.github:
            return []
        try:
            repo_obj = self.github.get_repo(repo)
            return [
                {
                    "number": issue.number,
                    "title": issue.title,
                    "state": issue.state,
                    "url": issue.html_url
                }
                for issue in repo_obj.get_issues(state="open")[:10]
            ]
        except Exception as e:
            logger.error(f"GitHub error: {e}")
            return []


def interactive_session():
    """Run interactive session"""
    print("\n" + "="*70)
    print("🤖 Enhanced AI Bot - With Full Emotional Intelligence & Intellect")
    print("="*70)
    
    bot = EnhancedAIBot(model=os.getenv("LLM_MODEL", "mistral"))
    
    print("\nBot Personality Overview:")
    print(bot.show_personality())
    
    print("\nCommands:")
    print("  'personality' - Show detailed personality")
    print("  'state' - Show current emotional/intellectual state")
    print("  'search <query>' - Search the web with emotional awareness")
    print("  'think <topic>' - Deep intellectual analysis")
    print("  'reset' - Reset conversation")
    print("  'exit' - Exit the bot")
    print("  Or just chat naturally!\n")
    print("="*70 + "\n")
    
    while True:
        try:
            user_input = input(f"\n[{bot.emotional_state.current_emotion.value}] You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == "exit":
                print(f"\nBot: Goodbye! It was meaningful to interact with you. 💙")
                break
            
            if user_input.lower() == "personality":
                print(f"\nBot:\n{bot.show_personality()}")
                continue
            
            if user_input.lower() == "state":
                state = bot.get_current_state()
                print(f"\nBot State:\n{json.dumps(state, indent=2)}")
                continue
            
            if user_input.lower() == "reset":
                print(f"Bot: {bot.reset_conversation()}")
                continue
            
            if user_input.lower().startswith("search "):
                query = user_input[7:]
                result = bot.handle_search(query)
                print(f"\nBot:\n{result}")
                continue
            
            if user_input.lower().startswith("think "):
                topic = user_input[6:]
                result = bot.handle_deep_thinking(topic)
                print(f"\nBot:\n{result}")
                continue
            
            # Natural conversation
            result = bot.process_user_input(user_input)
            
            print(f"\nBot [{bot.emotional_state.current_emotion.value}]:")
            print(result["message"])
            
            if result["emotional_context"]["empathy_offered"]:
                print(f"\n[Emotional Context: Empathy actively engaged]")
        
        except KeyboardInterrupt:
            print("\n\nBot: Goodbye! Take care of yourself. 💙")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"Error occurred: {e}")


if __name__ == "__main__":
    interactive_session()
