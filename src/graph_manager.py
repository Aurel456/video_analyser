import networkx as nx
import json
import os
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List, Optional
from pyvis.network import Network

class KnowledgeEntry(BaseModel):
    subject: str = Field(description="The main entity of the fact")
    relation: str = Field(description="The relationship between subject and target")
    target: str = Field(description="The target entity or value of the relationship")
    fact: str = Field(description="A brief description of the full fact")

class KnowledgeList(BaseModel):
    entries: List[KnowledgeEntry]

class KnowledgeGraphManager:
    def __init__(self, storage_path="data/knowledge_graph.json"):
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph = nx.MultiDiGraph()
        self.load_graph()

    def load_graph(self):
        if self.storage_path.exists():
            try:
                with open(self.storage_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for node in data.get('nodes', []):
                        self.graph.add_node(node['id'], **node.get('attributes', {}))
                    for edge in data.get('edges', []):
                        self.graph.add_edge(
                            edge['source'],
                            edge['target'],
                            relation=edge['relation'],
                            fact=edge['fact'],
                            source_url=edge['source_url'],
                            video_id=edge['video_id']
                        )
            except Exception as e:
                print(f"Error loading graph: {e}")

    def save_graph(self):
        data = {
            'nodes': [{'id': n, 'attributes': self.graph.nodes[n]} for n in self.graph.nodes],
            'edges': [
                {
                    'source': u,
                    'target': v,
                    'relation': d['relation'],
                    'fact': d['fact'],
                    'source_url': d['source_url'],
                    'video_id': d.get('video_id', '')
                }
                for u, v, d in self.graph.edges(data=True)
            ]
        }
        with open(self.storage_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def extract_knowledge(self, text, model_name="groq", api_key=None):
        if not api_key:
            return []

        if model_name == "groq":
            llm = ChatGroq(api_key=api_key, model="llama3-70b-8192")
        else:
            llm = ChatGoogleGenerativeAI(api_key=api_key, model="gemini-1.5-flash")

        parser = JsonOutputParser(pydantic_object=KnowledgeList)

        prompt = ChatPromptTemplate.from_template(
            "Extract key facts, people, and their relationships from the following transcript.\n"
            "Focus on entities (subjects/targets) and how they are linked.\n"
            "Keep subjects and targets short (entity names).\n"
            "Format the output as a JSON object with an 'entries' list.\n"
            "{format_instructions}\n"
            "Transcript: {text}"
        )

        chain = prompt | llm | parser

        try:
            result = chain.invoke({
                "text": text[:30000],
                "format_instructions": parser.get_format_instructions()
            })
            return result.get('entries', [])
        except Exception as e:
            print(f"Extraction error: {e}")
            return []

    def add_knowledge(self, entries, video_id, source_url):
        for entry in entries:
            subj = str(entry.get('subject', '')).strip()
            target = str(entry.get('target', '')).strip()
            rel = str(entry.get('relation', '')).strip()
            fact = str(entry.get('fact', '')).strip()

            if not subj or not target:
                continue

            if not self.graph.has_node(subj):
                self.graph.add_node(subj, title=subj)
            if not self.graph.has_node(target):
                self.graph.add_node(target, title=target)

            exists = False
            if self.graph.has_edge(subj, target):
                existing_edges = self.graph.get_edge_data(subj, target)
                for key in existing_edges:
                    if existing_edges[key]['relation'] == rel and existing_edges[key]['video_id'] == video_id:
                        exists = True
                        break

            if not exists:
                self.graph.add_edge(subj, target, label=rel, relation=rel, fact=fact, source_url=source_url, video_id=video_id)

        self.save_graph()

    def get_conflicts(self):
        conflicts = []
        rel_map = {}
        for u, v, d in self.graph.edges(data=True):
            key = (u, d['relation'])
            if key not in rel_map:
                rel_map[key] = []
            rel_map[key].append({'target': v, 'fact': d['fact'], 'video_id': d['video_id'], 'source_url': d['source_url']})

        for (subj, rel), occurrences in rel_map.items():
            targets = set(o['target'] for o in occurrences)
            if len(targets) > 1:
                conflicts.append({
                    'subject': subj,
                    'relation': rel,
                    'occurrences': occurrences
                })
        return conflicts

    def reconcile_conflict(self, subject, relation, chosen_target, video_id):
        """Keep only the chosen fact for this subject/relation."""
        edges_to_remove = []
        for u, v, key, d in self.graph.edges(keys=True, data=True):
            if u == subject and d['relation'] == relation:
                # Remove if target or video_id is different from the chosen one
                if v != chosen_target or d['video_id'] != video_id:
                    edges_to_remove.append((u, v, key))

        for u, v, k in edges_to_remove:
            self.graph.remove_edge(u, v, key=k)

        self.save_graph()

    def visualize(self, output_path="data/graph.html"):
        net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="black", directed=True)

        for node in self.graph.nodes:
            net.add_node(node, label=node, title=node)

        for u, v, d in self.graph.edges(data=True):
            net.add_edge(u, v, label=d['relation'], title=d['fact'])

        net.save_graph(output_path)
        return output_path
