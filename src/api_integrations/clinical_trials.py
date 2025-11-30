import requests
from langchain_core.documents import Document
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

class ClinicalTrialsSearch:
    """Integration with ClinicalTrials.gov API for clinical trials data."""
    
    def __init__(self):
        """Initialize the ClinicalTrials.gov search client."""
        # Base URLs for both classic and modern API endpoints
        self.modern_api_url = "https://clinicaltrials.gov/api/v2"
        self.classic_api_url = "https://clinicaltrials.gov/api/query"
        self.logger = logging.getLogger(__name__)
        
    def search(self, query: str, max_results: int = 5) -> List[Document]:
        """Search for clinical trials matching the query.
        
        This uses the new ClinicalTrials.gov API v2.0 first, with fallback to
        classic API if needed.
        
        Args:
            query: Search query
            max_results: Maximum number of results to return
            
        Returns:
            List of Document objects with trial data
        """
        try:
            # First try the modern API
            return self._search_modern_api(query, max_results)
        except Exception as e:
            self.logger.warning(f"Modern API search failed: {e}. Falling back to classic API.")
            
            # Fallback to classic API
            try:
                return self._search_classic_api(query, max_results)
            except Exception as e2:
                self.logger.error(f"Classic API search also failed: {e2}")
                return []
    
    def _search_modern_api(self, query: str, max_results: int) -> List[Document]:
        """Search using the modern ClinicalTrials.gov API v2.0."""
        params = {
            "query.term": query,
            "pageSize": max_results,
            "format": "json"
        }
        
        response = requests.get(f"{self.modern_api_url}/studies", params=params)
        
        if not response.ok:
            raise Exception(f"API request failed with status {response.status_code}: {response.text}")
        
        data = response.json()
        studies = data.get("studies", [])
        documents = []
        
        for study in studies:
            protocol = study.get("protocolSection", {})
            identification = protocol.get("identificationModule", {})
            status = protocol.get("statusModule", {})
            design = protocol.get("designModule", {})
            conditions = protocol.get("conditionsModule", {})
            interventions = protocol.get("interventionsModule", {})
            
            # Extract NCT ID
            nct_id = identification.get("nctId", "Unknown ID")
            
            # Extract study title
            title = identification.get("officialTitle", identification.get("briefTitle", "Untitled Study"))
            
            # Format basic information
            basic_info = f"Title: {title}\n\n"
            
            # Add summary/description if available
            description = protocol.get("descriptionModule", {}).get("briefSummary", "")
            if description:
                basic_info += f"Description: {description}\n\n"
            
            # Add status information
            status_info = status.get("statusVerifiedDate", "")
            recruitment_status = status.get("overallStatus", "Unknown")
            basic_info += f"Status: {recruitment_status} (as of {status_info})\n\n"
            
            # Add design information
            study_type = design.get("studyType", "Unknown type")
            phase = design.get("phases", ["Unknown phase"])[0] if design.get("phases") else "N/A"
            basic_info += f"Study Type: {study_type}, Phase: {phase}\n\n"
            
            # Add condition information
            condition_list = conditions.get("conditions", [])
            if condition_list:
                basic_info += f"Conditions: {', '.join(condition_list)}\n\n"
            
            # Add intervention information
            intervention_list = interventions.get("interventions", [])
            if intervention_list:
                basic_info += "Interventions:\n"
                for intervention in intervention_list:
                    int_type = intervention.get("type", "")
                    int_name = intervention.get("name", "")
                    basic_info += f"- {int_type}: {int_name}\n"
            
            # Create document
            doc = Document(
                page_content=basic_info,
                metadata={
                    "source": f"clinicaltrials.gov:{nct_id}",
                    "title": title,
                    "nct_id": nct_id,
                    "url": f"https://clinicaltrials.gov/study/{nct_id}",
                    "status": recruitment_status,
                    "phase": phase,
                    "study_type": study_type,
                    "verified_date": status_info,
                    "doc_type": "clinical_trial"
                }
            )
            documents.append(doc)
        
        return documents
    
    def _search_classic_api(self, query: str, max_results: int) -> List[Document]:
        """Search using the classic ClinicalTrials.gov API."""
        params = {
            "expr": query,
            "fmt": "json",
            "max_rnk": max_results
        }
        
        response = requests.get(f"{self.classic_api_url}/full_studies", params=params)
        
        if not response.ok:
            raise Exception(f"API request failed with status {response.status_code}: {response.text}")
        
        data = response.json()
        studies = data.get("FullStudiesResponse", {}).get("FullStudies", [])
        documents = []
        
        for study in studies:
            study_data = study.get("Study", {})
            protocol = study_data.get("ProtocolSection", {})
            identification = protocol.get("IdentificationModule", {})
            status = protocol.get("StatusModule", {})
            design = protocol.get("DesignModule", {})
            
            # Extract NCT ID
            nct_id = identification.get("NCTId", "Unknown ID")
            
            # Extract study title
            title = identification.get("OfficialTitle", identification.get("BriefTitle", "Untitled Study"))
            
            # Format basic information
            basic_info = f"Title: {title}\n\n"
            
            # Add summary/description if available
            description = protocol.get("DescriptionModule", {}).get("BriefSummary", "")
            if description:
                basic_info += f"Description: {description}\n\n"
            
            # Add status information
            status_info = status.get("StatusVerifiedDate", "")
            recruitment_status = status.get("OverallStatus", "Unknown")
            basic_info += f"Status: {recruitment_status} (as of {status_info})\n\n"
            
            # Add design information
            study_type = design.get("StudyType", "Unknown type")
            phases = design.get("PhaseList", {}).get("Phase", [])
            phase = phases[0] if phases else "N/A"
            basic_info += f"Study Type: {study_type}, Phase: {phase}\n\n"
            
            # Create document
            doc = Document(
                page_content=basic_info,
                metadata={
                    "source": f"clinicaltrials.gov:{nct_id}",
                    "title": title,
                    "nct_id": nct_id,
                    "url": f"https://clinicaltrials.gov/ct2/show/{nct_id}",
                    "status": recruitment_status,
                    "phase": phase,
                    "study_type": study_type,
                    "verified_date": status_info,
                    "doc_type": "clinical_trial"
                }
            )
            documents.append(doc)
        
        return documents
    
    def fetch_trial(self, nct_id: str) -> Optional[Document]:
        """Fetch full details of a specific clinical trial by NCT ID.
        
        Args:
            nct_id: The NCT identifier for the trial
            
        Returns:
            Document object with full trial details or None if not found
        """
        try:
            # Try modern API first
            url = f"{self.modern_api_url}/studies/{nct_id}"
            response = requests.get(url, params={"format": "json"})
            
            if not response.ok:
                # Fall back to classic API
                url = f"{self.classic_api_url}/full_studies"
                response = requests.get(url, params={"expr": nct_id, "fmt": "json"})
                
                if not response.ok:
                    self.logger.error(f"Failed to fetch trial {nct_id}: {response.status_code}")
                    return None
                
                # Process classic API response
                data = response.json()
                study = data.get("FullStudiesResponse", {}).get("FullStudies", [])[0]
                if not study:
                    return None
                
                return self._process_classic_trial(study)
            
            # Process modern API response
            data = response.json()
            return self._process_modern_trial(data)
            
        except Exception as e:
            self.logger.error(f"Error fetching trial {nct_id}: {e}")
            return None
    
    def _process_modern_trial(self, data: Dict[str, Any]) -> Document:
        """Process a trial from the modern API response."""
        protocol = data.get("protocolSection", {})
        results = data.get("resultsSection", {})
        derived = data.get("derivedSection", {})
        
        # Extract basic information
        identification = protocol.get("identificationModule", {})
        nct_id = identification.get("nctId", "Unknown ID")
        title = identification.get("officialTitle", identification.get("briefTitle", "Untitled Study"))
        
        # Build detailed content
        content = f"Title: {title}\n\n"
        
        # Add description
        description = protocol.get("descriptionModule", {})
        if description:
            brief_summary = description.get("briefSummary", "")
            detailed_description = description.get("detailedDescription", "")
            if brief_summary:
                content += f"Brief Summary: {brief_summary}\n\n"
            if detailed_description:
                content += f"Detailed Description: {detailed_description}\n\n"
        
        # Add eligibility criteria
        eligibility = protocol.get("eligibilityModule", {})
        if eligibility:
            criteria = eligibility.get("eligibilityCriteria", "")
            if criteria:
                content += f"Eligibility Criteria:\n{criteria}\n\n"
            
            gender = eligibility.get("sex", "")
            min_age = eligibility.get("minimumAge", "")
            max_age = eligibility.get("maximumAge", "")
            if any([gender, min_age, max_age]):
                content += f"Population: {gender} from {min_age} to {max_age}\n\n"
        
        # Add intervention details
        interventions = protocol.get("interventionsModule", {}).get("interventions", [])
        if interventions:
            content += "Interventions:\n"
            for intervention in interventions:
                int_type = intervention.get("type", "")
                int_name = intervention.get("name", "")
                int_desc = intervention.get("description", "")
                content += f"- {int_type}: {int_name}\n"
                if int_desc:
                    content += f"  Description: {int_desc}\n"
            content += "\n"
        
        # Add outcome measures
        outcomes = protocol.get("outcomesModule", {})
        primary_outcomes = outcomes.get("primaryOutcomes", [])
        secondary_outcomes = outcomes.get("secondaryOutcomes", [])
        
        if primary_outcomes:
            content += "Primary Outcomes:\n"
            for outcome in primary_outcomes:
                content += f"- {outcome.get('measure', '')}\n"
                if outcome.get('description'):
                    content += f"  Description: {outcome.get('description')}\n"
                if outcome.get('timeFrame'):
                    content += f"  Time Frame: {outcome.get('timeFrame')}\n"
            content += "\n"
        
        # Add results summary if available
        if results:
            content += "Results Summary Available\n\n"
        
        # Metadata for the document
        metadata = {
            "source": f"clinicaltrials.gov:{nct_id}",
            "title": title,
            "nct_id": nct_id,
            "url": f"https://clinicaltrials.gov/study/{nct_id}",
            "status": protocol.get("statusModule", {}).get("overallStatus", "Unknown"),
            "last_updated": protocol.get("statusModule", {}).get("lastUpdateSubmitDate", ""),
            "phase": protocol.get("designModule", {}).get("phases", ["N/A"])[0] if protocol.get("designModule", {}).get("phases") else "N/A",
            "study_type": protocol.get("designModule", {}).get("studyType", "Unknown"),
            "has_results": bool(results),
            "conditions": protocol.get("conditionsModule", {}).get("conditions", []),
            "doc_type": "clinical_trial"
        }
        
        return Document(page_content=content, metadata=metadata)
    
    def _process_classic_trial(self, study: Dict[str, Any]) -> Document:
        """Process a trial from the classic API response."""
        study_data = study.get("Study", {})
        protocol = study_data.get("ProtocolSection", {})
        results = study_data.get("ResultsSection", {})
        derived = study_data.get("DerivedSection", {})
        
        # Extract basic information
        identification = protocol.get("IdentificationModule", {})
        nct_id = identification.get("NCTId", "Unknown ID")
        title = identification.get("OfficialTitle", identification.get("BriefTitle", "Untitled Study"))
        
        # Build detailed content
        content = f"Title: {title}\n\n"
        
        # Add description
        description = protocol.get("DescriptionModule", {})
        if description:
            brief_summary = description.get("BriefSummary", "")
            detailed_description = description.get("DetailedDescription", "")
            if brief_summary:
                content += f"Brief Summary: {brief_summary}\n\n"
            if detailed_description:
                content += f"Detailed Description: {detailed_description}\n\n"
        
        # Add eligibility criteria
        eligibility = protocol.get("EligibilityModule", {})
        if eligibility:
            criteria = eligibility.get("EligibilityCriteria", "")
            if criteria:
                content += f"Eligibility Criteria:\n{criteria}\n\n"
            
            gender = eligibility.get("Gender", "")
            min_age = eligibility.get("MinimumAge", "")
            max_age = eligibility.get("MaximumAge", "")
            if any([gender, min_age, max_age]):
                content += f"Population: {gender} from {min_age} to {max_age}\n\n"
        
        # Add intervention details
        arms = protocol.get("ArmsInterventionsModule", {}).get("InterventionList", {}).get("Intervention", [])
        if arms:
            content += "Interventions:\n"
            for arm in arms:
                int_type = arm.get("InterventionType", "")
                int_name = arm.get("InterventionName", "")
                int_desc = arm.get("InterventionDescription", "")
                content += f"- {int_type}: {int_name}\n"
                if int_desc:
                    content += f"  Description: {int_desc}\n"
            content += "\n"
        
        # Add outcome measures
        outcomes = protocol.get("OutcomesModule", {})
        primary_outcomes = outcomes.get("PrimaryOutcomeList", {}).get("PrimaryOutcome", [])
        secondary_outcomes = outcomes.get("SecondaryOutcomeList", {}).get("SecondaryOutcome", [])
        
        if primary_outcomes:
            content += "Primary Outcomes:\n"
            for outcome in primary_outcomes:
                content += f"- {outcome.get('PrimaryOutcomeMeasure', '')}\n"
                if outcome.get('PrimaryOutcomeDescription'):
                    content += f"  Description: {outcome.get('PrimaryOutcomeDescription')}\n"
                if outcome.get('PrimaryOutcomeTimeFrame'):
                    content += f"  Time Frame: {outcome.get('PrimaryOutcomeTimeFrame')}\n"
            content += "\n"
        
        # Add results summary if available
        if results:
            content += "Results Summary Available\n\n"
        
        # Metadata for the document
        metadata = {
            "source": f"clinicaltrials.gov:{nct_id}",
            "title": title,
            "nct_id": nct_id,
            "url": f"https://clinicaltrials.gov/ct2/show/{nct_id}",
            "status": protocol.get("StatusModule", {}).get("OverallStatus", "Unknown"),
            "last_updated": protocol.get("StatusModule", {}).get("LastUpdateSubmitDate", ""),
            "phase": protocol.get("DesignModule", {}).get("PhaseList", {}).get("Phase", ["N/A"])[0] if protocol.get("DesignModule", {}).get("PhaseList", {}).get("Phase") else "N/A",
            "study_type": protocol.get("DesignModule", {}).get("StudyType", "Unknown"),
            "has_results": bool(results),
            "conditions": derived.get("ConditionBrowseModule", {}).get("ConditionMeshList", {}).get("ConditionMesh", []),
            "doc_type": "clinical_trial"
        }
        
        return Document(page_content=content, metadata=metadata)